# PTQ INT8 Pipeline for MobileNet-v2 on CIFAR-10

This repository provides a **Post-Training Quantization (PTQ)** pipeline for MobileNet-v2:

- INT8 weights (per-channel for conv, per-tensor for linear)
- INT8 activations using percentile calibration
- CPU-friendly, memory-safe implementation
- Achieves ~90–91.5% accuracy after PTQ
- Baseline FP32 accuracy ~91.7%

---

## Features

- **Weight Quantization**
  - Per-channel INT8 for convolution layers
  - Per-tensor INT8 for linear layers
  - BatchNorm and bias preserved in FP32

- **Activation Quantization**
  - Memory-safe activation collector
  - Percentile-based calibration
  - Fake INT8 activation hooks for evaluation

- **Evaluation**
  - Baseline FP32 model
  - Activation-only PTQ accuracy
  - Full INT8 weights + activation quantized model

- **Metadata**
  - Robust JSON metadata for quantized weights
  - Numpy -> Python conversion for JSON serialization

---

## Environment & Installation

**Recommended environment:**
- Python 3.8+
- PyTorch 1.12+ / 2.x
- CPU or GPU (GPU optional)

Install dependencies:

```bash
1.pip install torch torchvision numpy
2.Load dataset
3.copy the best_model.pt from the pruning