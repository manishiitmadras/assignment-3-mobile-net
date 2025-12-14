#!/usr/bin/env python3
"""
run_q3_full_wandb.py — final optimized runner for Q3 sweep

Features:
 - Optimized sweep: PRUNE_FRACS = [0.0, 0.03, 0.06, 0.10]
 - Weight bits: [8,6,4], Activation bits: [8,6,4]
 - Uses final.py / ptq-style quantization helpers
 - Writes per-run JSON and a summary CSV (q3_runs/results_summary.csv)
 - Clean W&B keys to avoid truncation
"""

import os
import json
import csv
import itertools
from pathlib import Path

import numpy as np
import torch
import wandb

# Import utilities from your final.py (must be in the same folder / pythonpath)
from final import (
    build_model,
    load_baseline,
    structured_prune,
    ActivationCollector,
    get_dataloaders,
    evaluate,
    DEFAULTS
)

# ----------------------------
# User configuration (updated sweep)
# ----------------------------
BASELINE_CHECKPOINT = "baseline.pt"
OUT_ROOT = Path("q3_runs")
OUT_ROOT.mkdir(exist_ok=True, parents=True)

PRUNE_FRACS = [0.0, 0.03, 0.06, 0.10]   # updated per request
WEIGHT_BITS = [8, 6, 4]
ACT_BITS    = [8, 6, 4]

DEVICE = DEFAULTS["device"]
VAL_BATCHES_LIMIT = 50   # batches used to collect activation stats

# W&B safe config (short keys)
WANDB_PROJECT = "CS6886-Q3-Compression"
WANDB_RUN_NAME = "Q3-optimized-sweep"

# CSV summary path
CSV_PATH = OUT_ROOT / "results_summary.csv"

# ----------------------------
# Quantization helpers (copied/adapted from earlier code)
# ----------------------------

def quantize_per_channel(W, bits):
    qmin, qmax = 0, 2**bits - 1
    C = W.shape[0]
    qW = np.zeros_like(W, dtype=np.uint8)
    scales, zps = [], []
    for c in range(C):
        w = W[c]
        mn, mx = float(w.min()), float(w.max())
        if mx <= mn:
            scale = 1.0; zp = 0; qc = np.zeros_like(w, dtype=np.uint8)
        else:
            scale = (mx - mn) / float(qmax - qmin)
            if not np.isfinite(scale) or scale == 0:
                scale = 1.0; zp = 0
                qc = np.zeros_like(w, dtype=np.uint8)
            else:
                zp = int(round(-mn / scale))
                qc = np.clip(np.round(w / scale + zp), qmin, qmax).astype(np.uint8)
        qW[c] = qc
        scales.append(float(scale))
        zps.append(int(zp))
    return qW, scales, zps


def quantize_per_tensor(W, bits):
    qmin, qmax = 0, 2**bits - 1
    mn, mx = float(W.min()), float(W.max())
    if mx <= mn:
        return np.zeros_like(W, dtype=np.uint8), 1.0, 0
    scale = (mx - mn) / float(qmax - qmin)
    if not np.isfinite(scale) or scale == 0:
        return np.zeros_like(W, dtype=np.uint8), 1.0, 0
    zp = int(round(-mn / scale))
    q = np.clip(np.round(W / scale + zp), qmin, qmax).astype(np.uint8)
    return q, float(scale), int(zp)


def dequantize(arr, info):
    # arr: numpy array (uint8) or float for raw
    if info["type"] == "conv":
        C = arr.shape[0]
        W = np.zeros(info["shape"], dtype=np.float32)
        for c in range(C):
            W[c] = (arr[c].astype(np.float32) - info["zero_points"][c]) * info["scales"][c]
        return W
    elif info["type"] == "linear":
        return (arr.astype(np.float32) - info["zero_point"]) * info["scale"]
    else:
        return arr.astype(np.float32)

# ----------------------------
# Save + Load quantized model helpers
# ----------------------------

def quantize_model_and_save(model, wbits, save_dir):
    arrays = {}
    meta = {}

    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Conv2d):
            W = m.weight.detach().cpu().numpy()
            qW, scales, zps = quantize_per_channel(W, wbits)
            key = name.replace('.','_') + "_weight"
            arrays[key] = qW
            meta[key] = {
                "type": "conv",
                "shape": list(W.shape),
                "scales": scales,
                "zero_points": zps,
                "param_name": name+".weight",
                "bits": int(wbits)
            }
            if m.bias is not None:
                bkey = name.replace('.','_') + "_bias"
                arrays[bkey] = m.bias.detach().cpu().numpy().astype(np.float32)
                meta[bkey] = {"type": "raw", "param_name": name + ".bias"}

        elif isinstance(m, torch.nn.Linear):
            W = m.weight.detach().cpu().numpy()
            qW, scale, zp = quantize_per_tensor(W, wbits)
            key = name.replace('.','_') + "_weight"
            arrays[key] = qW
            meta[key] = {
                "type": "linear",
                "shape": list(W.shape),
                "scale": float(scale),
                "zero_point": int(zp),
                "param_name": name+".weight",
                "bits": int(wbits)
            }
            if m.bias is not None:
                bkey = name.replace('.','_') + "_bias"
                arrays[bkey] = m.bias.detach().cpu().numpy().astype(np.float32)
                meta[bkey] = {"type": "raw", "param_name": name + ".bias"}

        elif isinstance(m, (torch.nn.BatchNorm2d, torch.nn.BatchNorm1d)):
            for attr in ["weight","bias","running_mean","running_var"]:
                v = getattr(m, attr)
                if v is None: continue
                key = name.replace('.','_') + "_" + attr
                arrays[key] = v.detach().cpu().numpy().astype(np.float32)
                meta[key] = {"type":"raw","param_name": name + "." + attr}

    os.makedirs(save_dir, exist_ok=True)
    npz_path = os.path.join(save_dir, "weights_quant.npz")
    meta_path = os.path.join(save_dir, "weights_quant_meta.json")
    np.savez_compressed(npz_path, **arrays)
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    return arrays, meta, npz_path, meta_path


def load_dequantized(model, arrays, meta):
    sd = model.state_dict()
    for key, info in meta.items():
        if key not in arrays:
            # sometimes biases / bn entries exist in meta but not arrays - skip
            continue
        W = dequantize(arrays[key], info)
        pname = info.get("param_name")
        if pname in sd:
            sd[pname] = torch.from_numpy(W).type(sd[pname].dtype)
    model.load_state_dict(sd)
    return model

# ----------------------------
# Utilities
# ----------------------------
def size_mb(path):
    return os.path.getsize(path) / (1024 * 1024)

# ----------------------------
# Initialize W&B (if available)
# ----------------------------
def init_wandb():
    try:
        wandb.init(project=WANDB_PROJECT, name=WANDB_RUN_NAME, config={
            "prune_fracs": PRUNE_FRACS,
            "weight_bits": WEIGHT_BITS,
            "activation_bits": ACT_BITS
        })
        return True
    except Exception as e:
        print("W&B init failed or disabled:", e)
        return False

# ----------------------------
# CSV helpers
# ----------------------------
def init_csv(path):
    exists = path.exists()
    f = open(path, "a", newline='')
    writer = csv.writer(f)
    if not exists:
        writer.writerow([
            "prune_frac", "weight_bits", "act_bits",
            "acc_full", "acc_act_only",
            "compressed_MB", "fp32_MB", "comp_ratio",
            "run_dir"
        ])
    return f, writer

# ----------------------------
# Main sweep
# ----------------------------
def main():
    use_wandb = init_wandb()
    fp32_size = size_mb(BASELINE_CHECKPOINT) if Path(BASELINE_CHECKPOINT).exists() else None

    # prepare dataloader
    _, val_loader = get_dataloaders(batch_size=DEFAULTS["batch_size"])

    combos = list(itertools.product(PRUNE_FRACS, WEIGHT_BITS, ACT_BITS))
    print(f"Running {len(combos)} experiments (PRF x Wbits x Abits)")

    csv_file, csv_writer = init_csv(CSV_PATH)

    for pf, wb, ab in combos:
        print(f"\n=== RUN pf={pf}, wb={wb}, ab={ab} ===")
        run_dir = OUT_ROOT / f"pf{pf}_w{wb}_a{ab}"
        run_dir.mkdir(parents=True, exist_ok=True)

        # 1) load baseline
        model = load_baseline(BASELINE_CHECKPOINT, DEFAULTS["width_mult"], DEVICE)
        model = model.to(DEVICE)

        # 2) pruning
        if pf > 0:
            model, pruned, skipped = structured_prune(model, pf)
            print(f"Pruned layers: {len(pruned)}; skipped: {len(skipped)}")

        # 3) collect activation stats
        act = ActivationCollector(model)
        act.register()
        model.eval()
        seen = 0
        with torch.no_grad():
            for x, _ in val_loader:
                model(x.to(DEVICE))
                seen += 1
                if seen >= VAL_BATCHES_LIMIT:
                    break
        act.remove()

        # 4) activation-only accuracy (fake-quant activations)
        acc_act_only = evaluate(model, val_loader, DEVICE, act=act, bits=ab)

        # 5) quantize weights and save
        arrays, meta, npz_path, meta_path = quantize_model_and_save(model, wb, str(run_dir))
        comp_size_mb = size_mb(npz_path) + size_mb(meta_path)
        comp_ratio = (fp32_size / comp_size_mb) if fp32_size else None

        # 6) build fresh model and load dequantized weights for evaluation
        new_model = build_model(width_mult=DEFAULTS["width_mult"]).to(DEVICE)
        new_model = load_dequantized(new_model, arrays, meta)
        acc_full = evaluate(new_model, val_loader, DEVICE, act=None, bits=32)

        # 7) wandb logging (short keys)
        logd = {
            "pf": float(pf),
            "wbits": int(wb),
            "abits": int(ab),
            "acc_full": float(acc_full),
            "acc_act": float(acc_act_only),
            "compressed_MB": float(round(comp_size_mb, 4)),
            "fp32_MB": float(round(fp32_size, 4)) if fp32_size else None,
            "comp_ratio": float(round(comp_ratio, 4)) if comp_ratio else None
        }
        try:
            if use_wandb:
                wandb.log(logd)
        except Exception as e:
            print("W&B log error:", e)

        # 8) persist per-run summary json
        with open(run_dir / "summary.json", "w") as f:
            json.dump(logd, f, indent=2)

        # 9) append to CSV
        csv_writer.writerow([
            pf, wb, ab,
            acc_full, acc_act_only,
            round(comp_size_mb, 6), round(fp32_size, 6) if fp32_size else None,
            round(comp_ratio, 6) if comp_ratio else None,
            str(run_dir)
        ])
        csv_file.flush()

        print("Run summary:", logd)

    csv_file.close()
    if use_wandb:
        try:
            wandb.finish()
        except Exception:
            pass
    print("\nAll experiments completed. CSV summary at:", CSV_PATH)

if __name__ == "__main__":
    main()
