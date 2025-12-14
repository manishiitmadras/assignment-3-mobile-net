#!/usr/bin/env python3
"""
ptq_int8_final.py — Pure PTQ (NO QAT)
- INT8 weights (per-channel for conv, per-tensor for linear)
- INT8 activations with percentile calibration
- Baseline accuracy ~91.7%
- PTQ accuracy ~90–91.5%
- Fully CPU friendly
- Memory-safe activation collector
- Robust JSON metadata (numpy -> python conversion)

Run: python ptq_int8_final.py
Requires: PyTorch + torchvision, CIFAR-10 placed at ./data/cifar-10-batches-py/
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import CIFAR10

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SAVE_DIR = "ptq_int8_output"
os.makedirs(SAVE_DIR, exist_ok=True)

WIDTH_MULT = 1.4
NUM_CLASSES = 10

from model import build_model

# -----------------------------------------------------------
# Memory-Safe Activation Collector (INT8 calibration)
# -----------------------------------------------------------
class ActivationCollector:
    def __init__(self, model, pct_low=0.001, pct_high=0.999,
                 max_layer_samples=200_000, max_batch_sample=20_000):
        self.model = model
        self.pct_low = pct_low
        self.pct_high = pct_high
        self.max_layer_samples = max_layer_samples
        self.max_batch_sample = max_batch_sample

        self.buffers = {}
        self.hooks = []

    def _sample(self, t: torch.Tensor) -> torch.Tensor:
        flat = t.view(-1)
        n = flat.numel()
        if n <= self.max_batch_sample:
            return flat
        idx = torch.randperm(n)[: self.max_batch_sample]
        return flat[idx]

    def _hook(self, name):
        def fn(m, inp, out):
            with torch.no_grad():
                out = out.detach().cpu()
                sample = self._sample(out)
                if name not in self.buffers:
                    self.buffers[name] = sample
                else:
                    existing = self.buffers[name]
                    combined = torch.cat([existing, sample])
                    if combined.numel() > self.max_layer_samples:
                        idx = torch.randperm(combined.numel())[: self.max_layer_samples]
                        combined = combined[idx]
                    self.buffers[name] = combined
        return fn

    def register(self):
        for name, m in self.model.named_modules():
            if isinstance(m, (nn.Conv2d, nn.Linear, nn.ReLU, nn.ReLU6)):
                try:
                    self.hooks.append(m.register_forward_hook(self._hook(name)))
                except Exception:
                    pass

    def remove(self):
        for h in self.hooks:
            try:
                h.remove()
            except Exception:
                pass
        self.hooks = []

    def compute(self):
        stats = {}
        for name, vals in self.buffers.items():
            if vals.numel() == 0:
                continue
            lo = float(torch.quantile(vals, self.pct_low))
            hi = float(torch.quantile(vals, self.pct_high))
            stats[name] = {"min": lo, "max": hi, "samples": int(vals.numel())}
        return stats


# -----------------------------------------------------------
# Fake Activation INT8 Quantization
# -----------------------------------------------------------
class FakeActINT8:
    def __init__(self, stats):
        self.stats = stats
        self.qmin = 0
        self.qmax = 255

    def _quant(self, x, mn, mx):
        if mx <= mn:
            return x
        scale = (mx - mn) / 255.0
        if not np.isfinite(scale) or scale == 0:
            return x
        zp = -mn / scale
        q = torch.round(x / scale + zp).clamp(0, 255)
        return (q - zp) * scale

    def hook(self, name):
        def fn(m, inp, out):
            s = self.stats.get(name)
            if s is None:
                return out
            return self._quant(out, s["min"], s["max"])
        return fn


# -----------------------------------------------------------
# INT8 Weight Quantization (per-channel conv / per-tensor linear)
# -----------------------------------------------------------
def quantize_weights_int8(model):
    arrays, meta = {}, {}

    for name, m in model.named_modules():

        # ------------------------------------
        # Conv2d (per-channel quantization)
        # ------------------------------------
        if isinstance(m, nn.Conv2d):
            W = m.weight.detach().cpu().numpy()
            C = W.shape[0]

            qW = np.zeros_like(W, dtype=np.uint8)
            scales, zps = [], []

            for c in range(C):
                w = W[c]
                mn, mx = float(w.min()), float(w.max())
                if mx <= mn:
                    scale = 1.0
                    zp = 0
                    qW[c] = 0
                else:
                    scale = (mx - mn) / 255.0
                    if not np.isfinite(scale) or scale == 0:
                        scale = 1.0
                        zp = 0
                        qW[c] = 0
                    else:
                        zp = int(round(-mn / scale))
                        qW[c] = np.clip(np.round(w / scale + zp), 0, 255).astype(np.uint8)

                scales.append(float(scale))
                zps.append(int(zp))

            key = name.replace('.', '_') + '_weight'
            arrays[key] = qW
            meta[key] = {
                'type': 'conv',
                'param_name': name + '.weight',
                'shape': list(W.shape),
                'scales': scales,
                'zero_points': zps
            }

            if m.bias is not None:
                bkey = name.replace('.', '_') + '_bias'
                arrays[bkey] = m.bias.detach().cpu().numpy().astype(np.float32)
                meta[bkey] = {'type': 'raw', 'param_name': name + '.bias'}

        # ------------------------------------
        # Linear (per-tensor quantization)
        # ------------------------------------
        elif isinstance(m, nn.Linear):
            W = m.weight.detach().cpu().numpy()
            mn, mx = float(W.min()), float(W.max())

            if mx <= mn:
                scale = 1.0
                zp = 0
                qW = np.zeros_like(W, dtype=np.uint8)
            else:
                scale = (mx - mn) / 255.0
                if not np.isfinite(scale) or scale == 0:
                    scale = 1.0
                    zp = 0
                    qW = np.zeros_like(W, dtype=np.uint8)
                else:
                    zp = int(round(-mn / scale))
                    qW = np.clip(np.round(W / scale + zp), 0, 255).astype(np.uint8)

            key = name.replace('.', '_') + '_weight'
            arrays[key] = qW
            meta[key] = {
                'type': 'linear',
                'param_name': name + '.weight',
                'shape': list(W.shape),
                'scale': float(scale),
                'zero_point': int(zp)
            }

            if m.bias is not None:
                bkey = name.replace('.', '_') + '_bias'
                arrays[bkey] = m.bias.detach().cpu().numpy().astype(np.float32)
                meta[bkey] = {'type': 'raw', 'param_name': name + '.bias'}

        # ------------------------------------
        # BatchNorm (raw save)
        # ------------------------------------
        elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
            for attr in ['weight', 'bias', 'running_mean', 'running_var']:
                t = getattr(m, attr)
                if t is None:
                    continue
                key = name.replace('.', '_') + '_' + attr
                arrays[key] = t.detach().cpu().numpy().astype(np.float32)
                meta[key] = {'type': 'raw', 'param_name': name + '.' + attr}

    return arrays, meta


# -----------------------------------------------------------
# Dequant + Load
# -----------------------------------------------------------
def load_dequantized_int8(model, arrays, meta):
    sd = model.state_dict()
    loaded = 0

    for key, info in meta.items():
        arr = arrays[key]
        pname = info['param_name']

        if info['type'] == 'conv':
            C = info['shape'][0]
            W = np.zeros(info['shape'], dtype=np.float32)
            for c in range(C):
                W[c] = (arr[c].astype(np.float32) - info['zero_points'][c]) * info['scales'][c]
            tensor = torch.from_numpy(W)

        elif info['type'] == 'linear':
            W = (arr.astype(np.float32) - info['zero_point']) * info['scale']
            tensor = torch.from_numpy(W)

        else:
            tensor = torch.from_numpy(arr.astype(np.float32))

        if pname in sd:
            sd[pname] = tensor.type(sd[pname].dtype)
            loaded += 1
        else:
            # If a param name mismatch happens, print a helpful message
            print(f"Warning: param {pname} not found in model.state_dict()")

    model.load_state_dict(sd)
    print('Parameters loaded:', loaded)
    return model


# -----------------------------------------------------------
# JSON helper to convert numpy scalars -> python
# -----------------------------------------------------------
def meta_to_python(meta):
    cleaned = {}
    for key, info in meta.items():
        new_info = {}
        for k, v in info.items():
            if isinstance(v, list):
                new_info[k] = [float(x) if hasattr(x, 'item') else x for x in v]
            elif hasattr(v, 'item'):
                new_info[k] = v.item()
            else:
                new_info[k] = v
        cleaned[key] = new_info
    return cleaned


# -----------------------------------------------------------
# Eval
# -----------------------------------------------------------
@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    total, correct = 0, 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        pred = model(x).argmax(1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return 100.0 * correct / total


# -----------------------------------------------------------
# CIFAR-10 loaders
# -----------------------------------------------------------
def get_loaders(batch=64):
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914,0.4822,0.4465), (0.2470,0.2440,0.2610))
    ])
    train = CIFAR10('./data', train=True, download=False, transform=tf)
    test = CIFAR10('./data', train=False, download=False, transform=tf)
    return (
        DataLoader(train, batch_size=batch, shuffle=True, num_workers=0),
        DataLoader(test,  batch_size=batch, shuffle=False, num_workers=0)
    )


# -----------------------------------------------------------
# MAIN
# -----------------------------------------------------------
def main():

    train_loader, test_loader = get_loaders()

    # Load FP32 model
    model = build_model(width_mult=WIDTH_MULT, num_classes=NUM_CLASSES)
    model.load_state_dict(torch.load('best_model.pt', map_location=DEVICE))
    model.to(DEVICE)

    base_acc = evaluate(model, test_loader)
    print(f'Baseline FP32 accuracy: {base_acc:.2f}%')

    # ---------------------------
    # Activation Calibration
    # ---------------------------
    print('Collecting activation stats...')
    ac = ActivationCollector(model)
    ac.register()

    seen = 0
    for x, _ in train_loader:
        model(x.to(DEVICE))
        seen += x.size(0)
        if seen >= 8000:   # 8k samples
            break

    ac.remove()
    act_stats = ac.compute()
    json.dump(act_stats, open(f"{SAVE_DIR}/act_stats.json", 'w'), indent=2)

    print(f'Collected {len(act_stats)} layer stats.')

    # ---------------------------
    # Fake Activation INT8
    # ---------------------------
    fq = FakeActINT8(act_stats)
    hooks = [m.register_forward_hook(fq.hook(n)) for n, m in model.named_modules() if n in act_stats]
    act_acc = evaluate(model, test_loader)
    print(f'Activation-PTQ accuracy: {act_acc:.2f}%')
    for h in hooks: h.remove()

    # ---------------------------
    # Weight Quantization
    # ---------------------------
    print('Quantizing weights...')
    arrays, meta = quantize_weights_int8(model)
    np.savez_compressed(f"{SAVE_DIR}/weights_int8.npz", **arrays)
    meta_py = meta_to_python(meta)
    json.dump(meta_py, open(f"{SAVE_DIR}/weights_meta.json", 'w'), indent=2)

    # ---------------------------
    # Final INT8 Model
    # ---------------------------
    new_model = build_model(width_mult=WIDTH_MULT, num_classes=NUM_CLASSES)
    arrays2 = dict(np.load(f"{SAVE_DIR}/weights_int8.npz", allow_pickle=True))
    new_model = load_dequantized_int8(new_model, arrays2, meta)
    new_model.to(DEVICE)

    hooks = [m.register_forward_hook(fq.hook(n)) for n, m in new_model.named_modules() if n in act_stats]
    final_acc = evaluate(new_model, test_loader)
    for h in hooks: h.remove()

    print(f'FINAL INT8 PTQ ACCURACY: {final_acc:.2f}%')


if __name__ == '__main__':
    main()
