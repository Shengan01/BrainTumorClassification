# TinyHybrid: Efficient CNN-Transformer Hybrid Architecture for Brain Tumor Classification

Code for the paper [TinyHybrid: Ultra-Efficient CNN-Transformer Architecture for Edge-Deployable Brain Tumor Classification](https://ceur-ws.org/Vol-4275/paper10.pdf) (CEUR-WS Vol-4275, SuRE 2026 @ IJCAI-ECAI).

> **Note on operation counts:** the paper reports 0.047 GFLOPs for TinyHybrid. The code here recounts it as 0.055 GFLOPs, because the earlier counting tool did not include the attention layers. The tables below use the recount.

## Abstract

This work presents TinyHybrid, an ultra-efficient hybrid CNN-Transformer architecture designed for brain tumor classification from MRI images. While state-of-the-art models such as Swin Transformer achieve high accuracy, they require substantial computational resources (86.7M parameters, 15.2 GFLOPs), limiting their applicability in resource-constrained clinical settings. Our proposed TinyHybrid achieves competitive classification performance (94.58% accuracy, 0.992 AUC) while requiring only **89K parameters** and **0.055 GFLOPs** (multiply-accumulate operations)—representing a **975x reduction in parameters** and **281x reduction in computational cost** compared to Swin Transformer. Additionally, we present a full-scale Hybrid model that achieves 97.10% accuracy with 2.25M parameters and 2.95 GFLOPs. It is small in parameters and weight size, but needs more operations than mobile baselines such as MobileViT (1.52 GFLOPs). Comprehensive ablation studies validate the contribution of each architectural component, including channel attention, spatial attention, transformer encoder, and attention pooling mechanisms.

---

## Table of Contents

1. [Introduction](#introduction)
2. [Dataset](#dataset)
3. [Methodology](#methodology)
   - [Architecture Overview](#architecture-overview)
   - [Hybrid Model](#hybrid-model)
   - [TinyHybrid Model](#tinyhybrid-model)
   - [Training Methodology](#training-methodology)
4. [Experimental Results](#experimental-results)
   - [Performance Comparison](#performance-comparison)
   - [Computational Efficiency](#computational-efficiency)
   - [Ablation Studies](#ablation-studies)
   - [Cross-Dataset Generalization](#cross-dataset-generalization)
5. [Interpretability Analysis](#interpretability-analysis)
6. [Installation and Usage](#installation-and-usage)
7. [Project Structure](#project-structure)
8. [Citation](#citation)

---

## Introduction

Brain tumor classification from MRI scans is a critical task in medical diagnostics, where accurate and timely diagnosis can significantly impact patient outcomes. While deep learning approaches have demonstrated remarkable success in this domain, state-of-the-art models often require extensive computational resources, presenting challenges for deployment in clinical environments with limited hardware infrastructure.

This work addresses this gap by proposing efficient hybrid CNN-Transformer architectures that achieve competitive accuracy while dramatically reducing computational requirements. Our key contributions include:

1. **TinyHybrid**: An ultra-efficient model with only 89K parameters achieving 94.58% accuracy
2. **Hybrid**: A balanced model with 2.25M parameters achieving 97.10% accuracy
3. **Comprehensive ablation studies** validating the contribution of each architectural component
4. **Multi-level interpretability analysis** including attention maps, GradCAM, and SHAP visualizations

---

## Dataset

We evaluate our models on the publicly available Brain Tumor MRI Dataset, comprising MRI scans across four diagnostic categories.

### Dataset Statistics

| Split | Total | Glioma | Meningioma | No Tumor | Pituitary |
|-------|-------|--------|------------|----------|-----------|
| Training | 5,712 | 1,321 | 1,339 | 1,595 | 1,457 |
| Testing | 1,311 | 300 | 306 | 405 | 300 |
| **Total** | **7,023** | **1,621** | **1,645** | **2,000** | **1,757** |

### Class Distribution

![Dataset Distribution](figures/dataset_distribution.png)

The dataset exhibits near-balanced class distribution, with the No Tumor class being slightly more represented. Training images are further split into 90% training and 10% validation sets for model development.

### Preprocessing Pipeline

- **Resolution**: All images resized to 224x224 pixels
- **Channels**: Grayscale (1 channel) for our hybrid models; RGB (3 channels) for pretrained baselines
- **Normalization**: Mean=0.5, Std=0.5 for grayscale; ImageNet statistics for RGB

### Data Augmentation

Training augmentation includes:
- Random horizontal flip
- Random rotation (±15 degrees)
- Random affine transformation (translation: 5%, scale: 95-105%)
- Gaussian blur (10% probability)

---

## Methodology

### Architecture Overview

Our hybrid architecture combines the local feature extraction capabilities of Convolutional Neural Networks with the global context modeling of Transformers. The architecture comprises four main components:

1. **CNN Tokenizer**: Efficient feature extraction using depthwise separable convolutions
2. **Attention Mechanisms**: Channel and spatial attention for feature refinement
3. **Transformer Encoder**: Global context modeling with multi-head self-attention
4. **Attention Pooling**: Learned aggregation for classification

![Hybrid Architecture](figures/hybrid_architecture.png)

### Hybrid Model

The full Hybrid model is designed for scenarios where computational resources are available but efficiency is still valued.

#### Architecture Specifications

| Component | Specification |
|-----------|--------------|
| CNN Tokenizer | 3 stages (8→16→32 channels) |
| Block Type | Depthwise Separable with Residual |
| Feature Map | 28×28 (784 tokens) |
| Hidden Dimension | 256 |
| Transformer Layers | 4 |
| Attention Heads | 4 |
| MLP Dimension | 512 |
| Dropout | 0.2 |
| **Total Parameters** | **2.25M** |
| **GFLOPs** | **2.95** |

#### CNN Tokenizer

The CNN tokenizer employs efficient residual blocks with depthwise separable convolutions:

```
Input (1, 224, 224)
    ↓
Initial Conv (1→8 channels)
    ↓
Stage 1: EfficientResidualBlock(8→8) + MaxPool2d
    ↓
Stage 2: EfficientResidualBlock(8→16) + MaxPool2d
    ↓
Stage 3: EfficientResidualBlock(16→32) + MaxPool2d
    ↓
Channel Attention
    ↓
Spatial Attention
    ↓
1×1 Projection (32→256)
    ↓
Output Tokens (784, 256)
```

#### Attention Mechanisms

**Channel Attention**: Squeeze-and-excitation style mechanism that recalibrates channel-wise feature responses:

$$\text{CA}(X) = X \cdot \sigma(\text{FC}(\text{GAP}(X)))$$

**Spatial Attention**: Convolutional attention that highlights spatially important regions:

$$\text{SA}(X) = X \cdot \sigma(\text{Conv}_{3\times3}(X))$$

#### Transformer Encoder

The transformer encoder consists of standard encoder layers with:
- Multi-head self-attention (4 heads)
- Layer normalization after each residual connection (post-norm)
- Feed-forward network (256→512→256)
- Learnable positional embeddings (512 positions, linearly interpolated to the 785 needed by Hybrid)
- A CLS token is prepended, but attention pooling then runs over all tokens (CLS included)

### TinyHybrid Model

TinyHybrid is our ultra-efficient variant designed for resource-constrained environments.

![TinyHybrid Architecture](figures/TinyHybrid_architecture.png)

#### Architecture Specifications

| Component | Specification |
|-----------|--------------|
| CNN Tokenizer | 3 stages (8→16→24 channels) |
| Block Type | Depthwise Separable with Residual |
| Feature Map | 14×14 (196 tokens) |
| Hidden Dimension | 64 |
| Transformer Layers | 2 |
| Attention Heads | 2 |
| MLP Dimension | 128 |
| Dropout | 0.2 |
| **Total Parameters** | **89K** |
| **GFLOPs** | **0.055** |

Key efficiency optimizations:
- Reduced hidden dimension (64 vs 256)
- Fewer transformer layers (2 vs 4)
- Smaller feature map (14×14 vs 28×28)
- Narrower channel widths (24 maximum vs 32)

### Training Methodology

#### Optimization Configuration

| Parameter | Custom Models | Pretrained Baselines |
|-----------|--------------|---------------------|
| Epochs | 150 | 20 |
| Learning Rate | 3×10⁻⁴ | 1×10⁻⁴ |
| Optimizer | AdamW | AdamW |
| Weight Decay | 1×10⁻⁴ | 1×10⁻⁴ |
| Scheduler | Cosine Annealing | Cosine Annealing |
| Early Stopping Patience | 15 | 5 |
| Label Smoothing | 0.1 | 0.1 |

#### Cross-Validation

All models are evaluated using 3-fold cross-validation on the training set, with the best-performing fold selected for final test evaluation. This ensures robust performance estimation and prevents overfitting to a single train-validation split.

#### Key Training Constants

Set in `src/config.py`; the batch size is the `--batch_size` option (default 32).

| Constant | Value | Description |
|----------|-------|-------------|
| `IMG_SIZE` | 224 | Input image resolution |
| `SEED` | 42 | Random seed for reproducibility |
| `N_FOLDS` | 3 | Cross-validation folds |
| `MIN_DELTA` | 0.001 | Early stopping minimum improvement |
| `WEIGHT_DECAY` | 1×10⁻⁴ | AdamW weight decay |

---

## Experimental Results

### Performance Comparison

We compare our proposed models against state-of-the-art architectures including traditional CNNs, Vision Transformers, and efficient hybrid models.

![Results Comparison](figures/final_results_table.png)

#### Test Set Results

GFLOPs here and below mean 10⁹ multiply-accumulate operations, counted with PyTorch's `FlopCounterMode` (convolutions, linear layers and attention matrix products).

| Model | Test Accuracy | Test AUC | Parameters (M) | GFLOPs |
|-------|--------------|----------|----------------|--------|
| **Hybrid** | **97.10%** | **0.993** | **2.25** | **2.95** |
| **Hybrid: Optimized** | **97.48%** | **0.996** | **2.25** | **2.95** |
| **TinyHybrid** | **94.58%** | **0.992** | **0.089** | **0.055** |
| **Tiny: No All Attn** | **96.49%** | **0.995** | **0.089** | **0.055** |
| MobileViT | 98.70% | 0.998 | 4.94 | 1.52 |
| MobileNetV3 | 97.25% | 0.998 | 4.21 | 0.22 |
| Swin Transformer | 99.31% | 0.999 | 86.75 | 15.43 |
| ViT | 98.47% | 0.999 | 85.80 | 17.56 |
| ResNet-50 | 98.40% | 0.999 | 23.52 | 4.09 |
| DenseNet-121 | 96.03% | 0.997 | 6.96 | 2.83 |
| EfficientNetV2-S | 98.47% | 0.998 | 20.18 | 2.85 |
| ConvNeXt | 97.71% | 0.999 | 87.57 | 15.35 |
| RegNetY-032 | 93.67% | 0.994 | 17.93 | 3.17 |

#### Key Observations

1. **Tiny: No All Attn vs MobileNetV3**: Our best TinyHybrid variant (96.49%) nearly matches MobileNetV3 (97.25%) while using **47× fewer parameters** (89K vs 4.21M) and **3.9× fewer operations** (0.055 vs 0.22 GFLOPs). This makes it the preferred choice for edge deployment.

2. **Tiny: No All Attn vs MobileViT**: Against MobileViT (98.70%), our best TinyHybrid trades 2.21% accuracy for **56× fewer parameters** and **28× fewer operations**, offering an extreme efficiency trade-off.

3. **Hybrid vs MobileViT**: Hybrid (97.10%) nearly matches MobileViT (98.70%) while using **2.2× fewer parameters** (2.25M vs 4.94M). It needs **1.9× more operations**, however (2.95 vs 1.52 GFLOPs).

4. **Hybrid: Optimized** achieves 97.48% accuracy—within 1.22% of MobileViT—making it an option when a small weight file matters more than the operation count.

### Confusion Matrices

#### Hybrid Model
![Hybrid Confusion Matrix](figures/confusion_matrix_hybrid.png)

#### TinyHybrid Model
![TinyHybrid Confusion Matrix](figures/confusion_matrix_tinyhybrid.png)

### Computational Efficiency

![Efficiency Comparison](figures/efficiency_comparison.png)

#### Efficiency Metrics Comparison

| Model | Parameters | vs TinyHybrid | GFLOPs | vs TinyHybrid |
|-------|------------|--------------|--------|---------------|
| TinyHybrid | 89K | 1.0× | 0.055 | 1.0× |
| Hybrid | 2.25M | 25× | 2.95 | 54× |
| MobileNetV3 | 4.21M | 47× | 0.22 | 3.9× |
| MobileViT | 4.94M | 56× | 1.52 | 28× |
| DenseNet-121 | 6.96M | 78× | 2.83 | 52× |
| ResNet-50 | 23.52M | 264× | 4.09 | 74× |
| ViT | 85.80M | 965× | 17.56 | 320× |
| Swin Transformer | 86.75M | 975× | 15.43 | 281× |

TinyHybrid needs far fewer resources than the large baselines. The full Hybrid is compact in parameters only: its operation count is comparable to DenseNet-121 and EfficientNetV2.

### Ablation Studies

Comprehensive ablation studies were conducted to validate the contribution of each architectural component for both Hybrid and TinyHybrid models.

#### Hybrid Ablation Results

| Ablation | Test Accuracy | Delta | GFLOPs |
|----------|--------------|-------|--------|
| **Full Hybrid** | **97.10%** | — | 2.95 |
| No Channel Attention | 95.12% | -1.98% | 2.95 |
| No Spatial Attention | 95.58% | -1.52% | 2.95 |
| No Transformer | 86.27% | -10.83% | 0.041 |
| No Attention Pooling | 96.80% | -0.30% | 2.95 |
| No Dropout | 96.64% | -0.46% | 2.95 |
| No All Attention | 97.10% | 0.00% | 2.95 |
| Reduced CNN Layers (2) | 96.57% | -0.53% | 2.94 |
| Simple DSC (no residual) | 97.33% | +0.23% | 2.93 |
| Inverted Residual | 95.19% | -1.91% | 2.95 |
| **Optimized** | **97.48%** | **+0.38%** | **2.95** |

#### TinyHybrid Ablation Results

| Ablation | Test Accuracy | Delta | GFLOPs |
|----------|--------------|-------|--------|
| **Full TinyHybrid** | **94.58%** | — | 0.055 |
| No Channel Attention | 95.88% | +1.30% | 0.055 |
| No Spatial Attention | 93.59% | -0.99% | 0.055 |
| No Transformer | 83.30% | -11.28% | 0.032 |
| No Attention Pooling | 94.13% | -0.45% | 0.055 |
| No Dropout | 93.90% | -0.68% | 0.055 |
| No All Attention | 96.49% | +1.91% | 0.055 |
| Reduced CNN Layers (2) | 93.90% | -0.68% | 0.050 |
| Simple DSC (no residual) | 92.37% | -2.21% | 0.038 |
| Inverted Residual | 96.03% | +1.45% | 0.061 |
| Optimized | 95.65% | +1.07% | 0.055 |

#### Key Ablation Findings

1. **Transformer encoder is critical**: Removing the transformer results in 10-11% accuracy drop for both models, confirming that global context modeling is essential for this task.

2. **Attention mechanisms contribute meaningfully**: Channel and spatial attention provide 1-2% accuracy improvements in Hybrid, though effects vary in TinyHybrid.

3. **Block type effects differ by scale**: Simple DSC works well for Hybrid (+0.23%) but hurts TinyHybrid (-2.21%), while Inverted Residual shows opposite effects.

4. **Best Hybrid configuration**: Hybrid: Optimized (no spatial attention, no dropout) achieves 97.48% accuracy (+0.38%).

5. **Best TinyHybrid configuration**: Tiny: No All Attn achieves 96.49% accuracy (+1.91%), suggesting that attention mechanisms may add unnecessary complexity at very small scales.

### Cross-Dataset Generalization

To evaluate generalization, the paper tests the models on the [Bangladesh Brain Cancer MRI Dataset](https://www.kaggle.com/datasets/orvile/brain-cancer-mri-dataset), which is not used in training. It has 6,056 images in three tumor classes (Glioma 2,004, Meningioma 2,004, Pituitary 2,048) and no "No Tumor" class, so the evaluation compares only the three tumor outputs. Run it with `python main.py --mode cross_eval`.

#### Cross-Dataset Results (as reported in the paper)

| Model | Accuracy | AUC | vs Test Set |
|-------|----------|-----|-------------|
| Swin Transformer | 98.1% | 0.999 | -1.2% |
| MobileViT | 96.6% | 0.997 | -2.1% |
| ResNet-50 | 94.9% | 0.992 | -3.5% |
| ViT | 93.7% | 0.989 | -4.8% |
| ConvNeXt | 90.4% | 0.988 | -8.7% |
| RegNetY-032 | 89.7% | 0.983 | -8.9% |
| DenseNet-121 | 89.6% | 0.985 | -8.5% |
| EfficientNetV2-S | 86.9% | 0.981 | -11.6% |
| **Tiny: No All Attn** | **86.0%** | **0.964** | -10.5% |
| **Hybrid: Optimized** | **82.2%** | **0.949** | -15.3% |
| MobileNetV3 | 81.6% | 0.952 | -15.7% |
| **Hybrid** | **81.3%** | **0.942** | -15.8% |
| **TinyHybrid** | **80.1%** | **0.956** | -14.5% |

#### Cross-Dataset Observations

1. **Pretrained baselines generalize better**: Swin, MobileViT and ResNet-50 keep 94-98% accuracy.
2. **Our models, trained from scratch, drop more** (10-16 points).
3. **Tiny: No All Attn (86.0%) is above MobileNetV3 (81.6%)** while using 47x fewer parameters.

---

## Interpretability Analysis

Understanding model decision-making is crucial for clinical applications. We provide multiple interpretability visualizations.

### TinyHybrid Attention Analysis

The figure shows GradCAM, SmoothGrad and transformer attention for one image of each class.

![TinyHybrid Attention Analysis](figures/hybrid_attention_tinyhybrid.png)

The highlighted regions include the tumor in some images, but also the skull, eye sockets and background. These maps show where the model responds; they do not establish that it relies on clinically relevant features.

### Additional Interpretability Methods

The project includes implementations of:
- **GradCAM**: Gradient-weighted class activation mapping for CNN layers
- **SHAP**: SHapley Additive exPlanations for feature attribution
- **Integrated Gradients**: Axiomatic attribution for neural networks
- **Occlusion Sensitivity**: Perturbation-based importance analysis

---

## Installation and Usage

### Requirements

```bash
pip install torch torchvision timm kagglehub scikit-learn matplotlib pandas numpy tqdm
```

For interpretability visualizations:
```bash
pip install captum shap
```

### Data

Download the [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) and unpack it into `brain-tumor-mri-dataset/` in the repository root.

### Quick Start

```bash
# Clone the repository
git clone https://github.com/Shengan01/BrainTumorClassification.git
cd BrainTumorClassification

# Run full pipeline (training + evaluation + visualization)
python main.py --mode pipeline --batch_size 32

# Train individual models with cross-validation
python main.py --mode cv --model Hybrid
python main.py --mode cv --model TinyHybrid

# Evaluate saved models on test set
python main.py --mode test

# Generate visualizations
python main.py --mode visualize

# Run efficiency comparison
python main.py --mode analyze
```

### Available Modes

| Mode | Description |
|------|-------------|
| `train` | Train Hybrid once on the fixed 90/10 train/validation split |
| `cv` | Cross-validation of one model (`--model`, e.g. `TinyHybrid`, `Tiny: No All Attn`, `MobileNetV3`) |
| `baselines` | Train and evaluate all baseline models |
| `ablation` | Train every ablation once on the fixed split |
| `test` | Evaluate all saved models on test set |
| `pipeline` | Full experimental pipeline (recommended) |
| `visualize` | Generate interpretability visualizations |
| `analyze` | Efficiency and complexity analysis |
| `compare` | Statistical comparison of CV results |
| `eda` | Exploratory data analysis |
| `cross_eval` | Cross-dataset evaluation |
| `benchmark` | Inference time and memory for all models |
| `profile` | Load time, memory and inference latency of Hybrid |

---

## Project Structure

```
TumorClassifier/
├── main.py                    # Entry point: one run_<mode>() function per --mode
├── src/
│   ├── config.py              # Configuration and hyperparameters
│   ├── data/
│   │   ├── dataset.py         # Data loading and splitting
│   │   └── transforms.py      # Augmentation and preprocessing
│   ├── models/
│   │   ├── hybrid.py          # CNN blocks, tokenizer, Hybrid and TinyHybrid (one shared class)
│   │   ├── components.py      # Channel/spatial attention, Transformer, attention pooling
│   │   ├── ablation.py        # The ten ablation variants, as a table
│   │   └── baselines.py       # Pretrained baseline models
│   ├── training/
│   │   ├── trainer.py         # Training loop with early stopping
│   │   └── early_stopping.py  # Early stopping implementation
│   ├── evaluation/
│   │   ├── metrics.py         # Accuracy, AUC, per-class metrics
│   │   ├── analysis.py        # Complexity and efficiency analysis
│   │   ├── interpretability.py # GradCAM, SHAP, attention analysis
│   │   ├── performance.py     # Profiling utilities
│   │   └── stats.py           # Statistical comparisons
│   └── visualization/
│       ├── plots.py           # Confusion matrix, results tables
│       └── eda.py             # Dataset visualization
├── experiments/
│   ├── models/                # Weights (<name>_model.pth), CV results, result CSVs
│   └── stats/                 # Training curves per run
├── visualizations/            # Generated figures
└── figures/                   # Figures for documentation
```

---

## Reproducibility

All experiments use a fixed random seed (42) for full reproducibility. Training uses:
- `torch.manual_seed(42)`
- `torch.cuda.manual_seed_all(42)`
- `torch.backends.cudnn.deterministic = True`
- `torch.backends.cudnn.benchmark = False`

---

## Limitations and Future Work

1. **Domain shift**: on the external Bangladesh dataset our models reach 80-86% accuracy, below the pretrained baselines.

2. **Class imbalance handling**: While the dataset is relatively balanced, weighted sampling or class-balanced loss could further improve per-class performance.

3. **Model compression**: Quantization and pruning could further reduce TinyHybrid's already minimal footprint for edge deployment.

4. **Multi-task learning**: Extending to tumor segmentation or grading as auxiliary tasks.

---

## Citation

Krystian Krukowski, Pawel Powroznik, Maria Skublewska-Paszkowska. "TinyHybrid: Ultra-Efficient CNN-Transformer Architecture for Edge-Deployable Brain Tumor Classification." SuRE Workshop at IJCAI-ECAI 2026, CEUR-WS Vol-4275. [PDF](https://ceur-ws.org/Vol-4275/paper10.pdf)

---

## Acknowledgments

We acknowledge the creators of the Brain Tumor MRI Dataset for making their data publicly available, and the developers of PyTorch, timm, and Captum for their excellent deep learning libraries.
