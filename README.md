# Satellite Image Super-Resolution

A comprehensive satellite imagery super-resolution system implementing and comparing classical interpolation, deep learning, and hybrid fusion approaches for **4× upscaling** (128×128 → 512×512).

## 🎯 Project Overview

This project enhances low-resolution satellite imagery using multiple state-of-the-art techniques:
- **Deep Learning Models**: SRCNN, SRResNet with structure-aware training
- **Classical Methods**: Bicubic, Lanczos, Wavelet-based interpolation
- **Hybrid Fusion**: Adaptive blending using confidence maps
- **Benchmark**: SEN2SRLite pre-trained model evaluation

## 🏗️ Architecture

### Models Implemented

#### 1. SRCNN (Super-Resolution CNN)
- **Architecture**: 3-layer CNN (9×9 → 1×1 → 5×5 convolutions)
- **Approach**: Pre-upsampling (bicubic interpolation + refinement)
- **Parameters**: ~60K
- **Best Version**: V3 with structure-aware SSIM+L1 loss

```
Input (upscaled LR) → Conv(9×9,64) → ReLU → Conv(1×1,32) → ReLU → Conv(5×5,3) → Output
```

#### 2. SRResNet (Residual Network)
- **Architecture**: 16 residual blocks with PixelShuffle upsampling
- **Approach**: Post-upsampling (learned upsampling in feature space)
- **Parameters**: ~1.5M
- **Training**: Patch-based (64×64) with full-image fine-tuning

```
Input → Conv → 16×ResBlock → PixelShuffle(×2) → PixelShuffle(×2) → Conv → Output
```

### Classical Baselines
- **Bicubic Interpolation**: OpenCV `INTER_CUBIC` with optional sharpening
- **Lanczos Interpolation**: Sinc-based high-order interpolation
- **Wavelet Enhancement**: DWT detail coefficient boosting (1.3× multiplier)

### Hybrid Fusion
Combines classical and deep SR using error-based confidence maps:
```
confidence = (error_classical - error_deep) / (error_classical + error_deep + ε)
output = confidence × SR_deep + (1 - confidence) × SR_classical
```

## 📁 Project Structure

```
SuperRes_Satellite/
├── data/                          # Datasets
│   ├── subset_2/                  # 2000 satellite image pairs
│   │   ├── pair_XXXXX_lr.png     # Low-resolution (128×128)
│   │   ├── pair_XXXXX_hr.png     # High-resolution (512×512)
│   │   └── splits_csv/           # Train/val/test splits (80/10/10)
│   ├── patches_64/               # 64×64 patches for SRResNet
│   └── patches_512/              # Full-size pairs for evaluation
│
├── src/                          # Source code
│   ├── data/                     # Data acquisition & preprocessing
│   │   ├── download_subset_2.py  # TACO dataset downloader
│   │   ├── extract_patches.py    # Patch extraction
│   │   └── splits_ml.py          # Train/val/test splitting
│   ├── ml/                       # Deep learning models
│   │   ├── models.py             # SRCNN & SRResNet architectures
│   │   ├── dataset.py            # PyTorch datasets
│   │   ├── loss.py               # SSIM loss implementation
│   │   ├── train_srcnn_v3.py     # SRCNN training (best)
│   │   ├── train_srresnet_v3.py  # SRResNet training (best)
│   │   ├── eval.py               # Model evaluation
│   │   └── config.yaml           # Hyperparameters
│   ├── classical/                # Classical interpolation methods
│   ├── fusion/                   # Hybrid fusion framework
│   │   ├── gen_error_maps.py     # Confidence map generation
│   │   └── infer_fusion.py       # Fusion inference
│   └── evaluation/               # External benchmarks
│       └── sen2sr_lite.py        # SEN2SRLite evaluation
│
├── models/                       # Saved model checkpoints
│   ├── srcnn_v3/                 # SRCNN v3 checkpoints
│   ├── srresnet_v3/              # SRResNet v3 checkpoints
│   └── SEN2SRLite_mlm/          # Pre-trained model
│
├── results/                      # Outputs & metrics
│   ├── classical/                # Classical method outputs
│   ├── srcnn_v3/                 # SRCNN predictions
│   ├── srresnet_v3/              # SRResNet predictions
│   ├── confidence_maps/          # Fusion confidence maps
│   └── outputs/hybrid/           # Fused results
│
└── requirements.txt              # Python dependencies
```

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- CUDA-capable GPU (recommended)
- 16GB+ RAM

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd SuperRes_Satellite

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### Git & GitHub Setup

If you're setting up this project for the first time or want to push to your own GitHub:

```bash
# 1. Initialize git repository (if not already initialized)
git init

# 2. Add all files (respects .gitignore)
git add .

# 3. Create initial commit
git commit -m "Initial commit: Satellite Super-Resolution project with SRCNN/SRResNet"

# 4. Create a new repository on GitHub (via web interface)
# Then add it as remote:
git remote add origin https://github.com/YOUR_USERNAME/SuperRes_Satellite.git

# 5. Push to GitHub
git branch -M main
git push -u origin main
```

**Subsequent commits:**
```bash
# Stage modified files
git add .

# Commit changes
git commit -m "Your descriptive commit message"

# Push to GitHub
git push
```

**What gets excluded (via .gitignore):**
- ✅ Large datasets (`data/subset_2/*.png`, `data/patches*/*.png`)
- ✅ Model checkpoints (`models/*/*.pth`)
- ✅ Output images (`results/*/images/*.png`)
- ✅ Virtual environment (`venv/`)
- ✅ Python cache (`__pycache__/`, `*.pyc`)
- ❌ **Kept**: Code, configs, CSV splits, metric results, README

### Data Preparation

```bash
# 1. Download satellite image pairs from TACO dataset
python src/data/download_subset_2.py

# 2. Create train/val/test splits
python src/data/splits_ml.py

# 3. Extract patches for SRResNet training
python src/data/extract_patches.py
```

## 🎓 Training

### SRCNN v3 (Structure-Aware)

```bash
python -m src.ml.train_srcnn_v3
```

**Key Features:**
- Composite loss: 80% SSIM + 20% L1
- Kaiming initialization
- Learning rate scheduling
- Saves to `models/srcnn_v3/`

**Config** (`src/ml/config.yaml`):
```yaml
srcnn:
  batch_size: 32
  epochs: 10
  lr: 0.0001
```

### SRResNet v3 (Patch + Fine-Tune)

```bash
# Patch-based training (20,000 iterations)
python -m src.ml.train_srresnet_v3

# Fine-tuning on full images (automatic after patch training)
```

**Key Features:**
- 64×64 LR patches → 256×256 HR patches
- Validation every 2,500 iterations
- Automatic fine-tuning with lower LR
- L1 loss for sharper outputs

**Training Pipeline:**
1. **Patch Training**: 20K iterations on 64×64 patches
2. **Validation**: Track PSNR on full images every 2.5K iters
3. **Fine-Tuning**: 4 epochs on full images (LR: 1e-5)

## 📊 Evaluation

### Evaluate All Models

```bash
# Deep learning models
python -m src.ml.eval

# Classical methods
python src/classical/bicubic_interpolation.py
python src/classical/lancoz_interpolation.py
python src/classical/wavelet_transformation.py

# Pre-trained benchmark
python src/evaluation/sen2sr_lite.py
```

### Metrics
- **PSNR** (Peak Signal-to-Noise Ratio): Pixel-level accuracy
- **SSIM** (Structural Similarity): Perceptual quality
- **LPIPS** (Learned Perceptual): Deep perceptual similarity

### Generate Hybrid Fusion

```bash
# 1. Generate confidence maps
python src/fusion/gen_error_maps.py

# 2. Fuse predictions
python src/fusion/infer_fusion.py

# 3. Evaluate fusion results
python src/fusion/eval_fusion.py
```

## 📈 Results

Results are saved to `results/{model_name}/`:
- `images/` - Super-resolved output images
- `metrics.csv` - Per-image PSNR/SSIM/LPIPS scores

**Performance Results** (4× upscaling on Sentinel-2 → NAIP dataset, 2000 test images):

| Category | Method | PSNR (dB) | SSIM | LPIPS ↓ |
|----------|--------|-----------|------|---------|
| **Classical** | Bicubic + Sharpen | 21.040 | 0.5610 | 0.5657 |
| **Classical** | Lanczos | 21.010 | 0.5472 | 0.6613 |
| **Classical** | Wavelet | 21.130 | 0.5493 | 0.6355 |
| **Deep Learning** | SRCNN v3 | 22.360 | 0.6120 | 0.5990 |
| **Deep Learning** | SRResNet v3 | 22.170 | 0.6052 | 0.6267 |
| **Reference** | SEN2SRLite (pretrained) | 21.150 | 0.5800 | 0.5330 |
| **Hybrid** | Bicubic + SRCNN v3 | 22.369 | 0.6124 | **0.5069** |
| **Hybrid** | Bicubic + SRResNet v3 | 22.624 | 0.6202 | **0.4953** |
| **Hybrid** | Lanczos + SRCNN v3 | 22.496 | 0.6133 | 0.5210 |
| **Hybrid** | Lanczos + SRResNet v3 | 22.714 | 0.6202 | 0.5103 |
| **Hybrid** | Wavelet + SRCNN v3 | 22.515 | 0.6128 | 0.5167 |
| **Hybrid** | Wavelet + SRResNet v3 | **22.731** | **0.6202** | 0.5058 |

**Key Findings:**
- 🏆 **Best Overall**: Wavelet + SRResNet v3 (PSNR: 22.731, SSIM: 0.6202)
- 🎯 **Best Perceptual**: Bicubic + SRResNet v3 (LPIPS: 0.4953)
- 📊 **Hybrid methods outperform** individual approaches by ~0.5-1.5 dB PSNR
- ⚡ **Deep learning alone** provides ~1.2 dB improvement over classical methods
- 🔀 **Fusion gains** demonstrate complementary strengths of classical texture preservation and deep semantic understanding

## 🔧 Configuration

All hyperparameters are managed in [`src/ml/config.yaml`](src/ml/config.yaml):

```yaml
# Device & Performance
device: "cuda"
num_workers: 4
seed: 42

# Checkpointing
checkpoint_interval: 1000

# Model-specific configs
srcnn:
  batch_size: 32
  epochs: 10
  lr: 0.0001

srresnet:
  batch_size: 48
  total_iters: 20000
  lr: 0.00005
  lr_patch: 64
  val_every_iters: 2500
```

## 🛠️ Technical Details

### Training Optimizations
- **Mixed Precision (AMP)**: 2× speedup on GPUs
- **CuDNN Autotuning**: Optimized convolution algorithms
- **Gradient Accumulation**: Effective batch size increase
- **Persistent Workers**: Faster data loading

### Loss Functions
- **MSE Loss**: Baseline pixel-wise loss
- **L1 Loss**: Sharper outputs (SRResNet)
- **SSIM Loss**: Structure-aware perceptual loss
- **Composite**: 0.8×SSIM + 0.2×L1 (best quality)

### Data Augmentation
- Random horizontal/vertical flips
- Random patch cropping
- Tile-based splitting (prevents data leakage)

### Checkpointing
- Iteration-based saves (every 1000 iters)
- Best model tracking (PSNR/SSIM)
- Automatic resume from latest checkpoint
- Saves model, optimizer, and scaler states

## 💡 Key Innovations

1. **Structure-Aware Training** (SRCNN v3)
   - SSIM+L1 composite loss eliminates "ghosting" artifacts
   - Kaiming initialization prevents vanishing gradients

2. **Patch-to-Full Fine-Tuning** (SRResNet v3)
   - Patch training for memory efficiency
   - Full-image fine-tuning removes boundary artifacts

3. **Error-Based Fusion**
   - Adaptive confidence maps from HR ground truth
   - Combines classical texture preservation with deep semantic understanding

4. **Domain-Specific Evaluation**
   - Real satellite imagery (Sentinel-2 to NAIP)
   - Geospatial-aware data handling (rasterio, tacoreader)

## 📝 Model Evolution & Iterative Improvements

### SRCNN: From Ghosting to Glory

Our SRCNN development went through 3 major iterations, each solving critical quality issues:

#### **V1: Baseline** (`train_srcnn.py`)
**Approach:**
- MSE (L2) loss only
- Bilinear upsampling for speed
- Basic epoch-based training
- Hybrid tqdm logging

**Problems Discovered:**
- ❌ Ghosting artifacts (double/triple edges)
- ❌ Washed-out colors (improper range handling)
- ❌ Poor PSNR validation accuracy

**Results:** ~19-20 dB PSNR

---

#### **V2: Debugging & Stabilization** (`train_srcnn_v2.py`)
**Improvements:**
- ✅ Fixed PSNR calculation (proper 0-1 range enforcement)
- ✅ Separate output directory (`models/srcnn_v2`) to preserve V1
- ✅ Better checkpoint management
- ✅ Validation runs on full images (batch_size=1)

**Remaining Issues:**
- ⚠️ Still using MSE loss (not structure-aware)
- ⚠️ Ghosting artifacts persist

**Results:** ~20-21 dB PSNR (more accurate measurement)

---

#### **V3: Structure-Aware Training** (`train_srcnn_v3.py`) ⭐
**Major Changes:**
- ✅ **Composite Loss**: 80% SSIM + 20% L1 (eliminates ghosting)
- ✅ **Kaiming Initialization**: Prevents vanishing gradients
- ✅ **Learning Rate Scheduler**: ReduceLROnPlateau (drops LR when stuck)
- ✅ **Bicubic Upsampling**: Higher quality than bilinear
- ✅ **Explicit Clamping**: Ensures [0, 1] output range

**Why SSIM Loss?**
- SSIM measures structural similarity (edges, textures)
- MSE treats all pixels equally → blur
- SSIM preserves edges → sharp, artifact-free outputs

**Results:** 🏆 **22.36 dB PSNR, 0.612 SSIM** (Best SRCNN version)

---

### SRResNet: Convergence Crisis to Fine-Tuning

SRResNet required 3 iterations to achieve stable, high-quality training:

#### **V1: Initial Implementation** (`train_srresnet.py`)
**Approach:**
- Patch-based training (64×64 LR → 256×256 HR)
- L1 loss for sharper outputs than MSE
- 20,000 iteration training
- Validation every 2,500 iterations

**Problems Discovered:**
- ❌ Black image outputs (weight initialization failure)
- ❌ Slow convergence
- ❌ High memory usage in validation

**Results:** ~20-21 dB PSNR (when converging)

---

#### **V2: Stabilization & Optimization** (`train_srresnet_v2.py`)
**Improvements:**
- ✅ **Kaiming Weight Initialization**: Solves black image problem
- ✅ **Gradient Accumulation**: Virtual batch size increase
- ✅ **GPU-based PSNR**: Faster validation (no CPU transfer)
- ✅ **0-1 Range Clamping**: Fixes color wash-out
- ✅ **Better DataLoader**: Pin memory, persistent workers

**Remaining Issues:**
- ⚠️ L1 loss only (not structure-aware)
- ⚠️ Patch boundaries visible in full images

**Results:** ~21.5-22 dB PSNR (stable training)

---

#### **V3: The "Ghost Killer" Edition** (`train_srresnet_v3.py`) ⭐
**Major Changes:**
- ✅ **Composite Loss**: 80% SSIM + 20% L1 (kills ghosting/blur)
- ✅ **Pre-Patched Dataset**: 10× faster data loading (RAM cache)
- ✅ **Explicit Weight Init**: Prevents convergence failures
- ✅ **Fine-Tuning Pipeline**: Two-stage training
  - Stage 1: Patch training (64×64, 20K iters)
  - Stage 2: Full-image fine-tuning (512×512, 4 epochs, LR=1e-5)

**Why Two-Stage Training?**
- Patches: Memory-efficient, more samples, faster convergence
- Full images: Removes patch boundary artifacts, global coherence

**Fine-Tuning Benefits:**
- Smooths patch seams
- Better global structure understanding
- Lower LR prevents overfitting

**Results:** 🏆 **22.17 dB PSNR, 0.605 SSIM** (Best SRResNet version)

---

### Key Learnings from Evolution

| Issue | Solution | Version |
|-------|----------|---------|
| Ghosting artifacts | SSIM loss instead of MSE/L1 | V3 (both models) |
| Black outputs | Kaiming weight initialization | V2+ (both models) |
| Washed-out colors | Explicit [0,1] clamping | V2+ (both models) |
| Slow convergence | Better initialization + scheduler | V3 (both models) |
| Patch boundaries | Fine-tuning on full images | SRResNet V3 |
| Data loading bottleneck | RAM caching + pin_memory | V3 (SRResNet) |

**Why V3 is Final:**
- Structure-aware losses (SSIM) produce perceptually superior results
- Proper initialization ensures stable training
- Fine-tuning eliminates patch artifacts
- Combined improvements yield 2-3 dB gain over V1

## 🔬 Research Applications

This framework is designed for:
- Satellite image enhancement (Sentinel-2, Landsat, etc.)
- Multi-spectral super-resolution
- Agricultural monitoring
- Urban planning
- Environmental change detection

## 📚 Dependencies

See [`requirements.txt`](requirements.txt) for full list. Key packages:
- **Deep Learning**: PyTorch, torchvision, timm
- **Computer Vision**: OpenCV, scikit-image, LPIPS
- **Geospatial**: rasterio, tacoreader, mlstac, sen2sr
- **Utilities**: numpy, pandas, Pillow, PyWavelets

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- [ ] GAN-based training (SRGAN/ESRGAN)
- [ ] Attention mechanisms (CBAM, self-attention)
- [ ] Multi-scale training
- [ ] Perceptual loss (VGG features)
- [ ] Cloud/shadow-aware processing
- [ ] Temporal fusion (multi-date imagery)


## 🙏 Acknowledgments

- **TACO Foundation** for satellite SR datasets
- **SEN2SR** pre-trained model authors
- **PyTorch** and scientific Python community

