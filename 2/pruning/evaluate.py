import os
import json
import torch
import numpy as np
from tqdm import tqdm

import torch.nn as nn
from torchvision.datasets import CIFAR10
from torchvision import transforms
from torch.utils.data import DataLoader

# ------------------------------------------------
# Import ONLY what exists in final.py
# ------------------------------------------------
from final import ActivationCollector, evaluate, load_quantized
from model import build_model

# ------------------------------------------------
# Configuration
# ------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 256
WIDTH_MULT = 1.4
ACT_BITS = 8

BASELINE_MODEL = "outputs/compressed/run_finetune_opt/best_model.pt"
NPZ_PATH = "outputs/compressed/run_finetune_opt/weights_quant.npz"
META_PATH = "outputs/compressed/run_finetune_opt/weights_quant_meta.json"

# ------------------------------------------------
# Utility: Compressed size
# ------------------------------------------------
def compute_compressed_size(npz_path, meta_path):
    weight_bytes = os.path.getsize(npz_path)
    meta_bytes = os.path.getsize(meta_path)
    total_bytes = weight_bytes + meta_bytes
    return {
        "weight_bytes": weight_bytes,
        "meta_bytes": meta_bytes,
        "total_bytes": total_bytes,
        "total_MB": total_bytes / (1024 * 1024)
    }

# ------------------------------------------------
# DataLoader
# ------------------------------------------------
def get_val_loader():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4914, 0.4822, 0.4465),
            (0.2470, 0.2440, 0.2610)
        )
    ])
    val_ds = CIFAR10(
        root="./data",
        train=False,
        download=True,
        transform=transform
    )
    return DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

# ------------------------------------------------
# Main Evaluation
# ------------------------------------------------
def main():
    val_loader = get_val_loader()

    # =================================================
    # 1️⃣ FP32 MODEL EVALUATION
    # =================================================
    model = build_model(width_mult=WIDTH_MULT).to(DEVICE)
    model.load_state_dict(torch.load(BASELINE_MODEL, map_location=DEVICE))
    model.eval()

    acc_fp32 = evaluate(model, val_loader, DEVICE)
    print(f"\n✅ FP32 Accuracy: {acc_fp32:.4f}")

    # =================================================
    # 2️⃣ ACTIVATION QUANTIZATION EVALUATION
    # =================================================
    act_collector = ActivationCollector(model)
    act_collector.register()

    with torch.no_grad():
        for x, _ in tqdm(val_loader, desc="Collecting activation stats"):
            model(x.to(DEVICE))

    act_collector.remove()

    acc_act = evaluate(
        model,
        val_loader,
        DEVICE,
        act=act_collector,
        bits=ACT_BITS
    )
    print(f"✅ Activation Quant ({ACT_BITS}-bit) Accuracy: {acc_act:.4f}")

    # =================================================
    # 3️⃣ FULLY COMPRESSED MODEL EVALUATION
    # =================================================
    comp_model = build_model(width_mult=WIDTH_MULT).to(DEVICE)
    comp_model = load_quantized(NPZ_PATH, META_PATH, comp_model)
    comp_model.eval()

    acc_comp = evaluate(
        comp_model,
        val_loader,
        DEVICE,
        act=act_collector,
        bits=ACT_BITS
    )
    print(f"✅ Fully Compressed Accuracy: {acc_comp:.4f}")

    # =================================================
    # 4️⃣ COMPRESSED MODEL SIZE
    # =================================================
    size_info = compute_compressed_size(NPZ_PATH, META_PATH)

    print("\n📦 Compressed Model Size")
    print(f"  Weights (.npz): {size_info['weight_bytes']/1024:.2f} KB")
    print(f"  Metadata:       {size_info['meta_bytes']/1024:.2f} KB")
    print(f"  TOTAL:          {size_info['total_MB']:.3f} MB")

    # =================================================
    # 5️⃣ SAVE SUMMARY
    # =================================================
    summary = {
        "accuracy": {
            "fp32": acc_fp32,
            "activation_quant": acc_act,
            "compressed_full": acc_comp
        },
        "compressed_size_MB": size_info["total_MB"]
    }

    with open("eval_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n📄 Evaluation complete. Saved eval_summary.json")

# ------------------------------------------------
# Entry Point
# ------------------------------------------------
if __name__ == "__main__":
    main()
