# MobileNet Compression & Fine-tuning Pipeline

This repository provides a fully optimized, W&B-enabled pipeline for **MobileNet-v2** compression, pruning, quantization, and fine-tuning on CIFAR-10.

---

## Features

- **Baseline & Fine-tuning**
  - Load a pre-trained MobileNet-v2 checkpoint
  - Configurable width multiplier
  - Stronger fine-tuning schedule with label smoothing and mixup
- **Compression**
  - Structured pruning (with skip-list support)
  - Weight quantization (per-channel for conv, per-tensor for linear)
  - Activation-only quantization
- **Training & Optimization**
  - SGD with momentum and weight decay
  - Cosine annealing learning rate
  - Mixed precision training (AMP)
  - Advanced augmentations: RandAugment, random crop, flip
- **Evaluation**
  - Float32 baseline, activation-only quant, full compressed inference
- **Logging & Checkpointing**
  - W&B logging for metrics, model, and artifacts
  - Checkpoint saving & resume support

---

## Environment & Installation

**Recommended environment:**
- Python 3.10+
- PyTorch 2.x
- GPU recommended for faster training

Install dependencies:

```bash
pip install torch torchvision tqdm
pip install wandb  # optional for logging
