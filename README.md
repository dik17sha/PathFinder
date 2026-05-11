# PathFinder: Hierarchical Graph Neural Networks for Histopathological Image Classification

A comprehensive deep learning pipeline for classifying histopathological images using hierarchical graph representations. PathFinder combines cell-level and tissue-level graph neural networks to achieve state-of-the-art performance on breast cancer histology classification tasks.

## Overview

PathFinder implements the **HACT-Net** (HieArchical Cell-to-Tissue) architecture, which models histopathological images as hierarchical graph representations:

- **Cell Graphs (CG)**: Nodes represent individual cell nuclei, edges encode nucleus-nucleus interactions
- **Tissue Graphs (TG)**: Nodes represent tissue regions, edges encode tissue-tissue interactions  
- **Hierarchical Graphs (HACT)**: Unified representation combining both levels with assignment matrices linking cells to tissues

The pipeline processes H&E (Hematoxylin and Eosin) stained histopathology images through multiple stages:

```
Raw H&E Image 
    ↓
Stain Normalization
    ↓
Nuclei Detection & Cell Graph Construction
    ↓
Tissue Detection & Tissue Graph Construction
    ↓
Assignment Matrix Generation
    ↓
Graph Neural Network Classification
```

## Key Features

✨ **Complete Pipeline**: From raw histopathology images to final predictions  
🧠 **Multiple Model Architectures**: Cell Graph GNN, Tissue Graph GNN, and Hierarchical HACT-Net  
📊 **BRACS Dataset Support**: Pre-configured for breast cancer histology classification (7 classes)  
⚙️ **Production Ready**: Training, validation, testing, and inference scripts included  
🎯 **State-of-the-Art Performance**: HACT-Net achieves 61.7% accuracy on BRACS dataset  
📈 **MLflow Integration**: Experiment tracking and model logging built-in  
🐍 **Python-Based**: Leverages PyTorch, DGL, and histocartography libraries  

## Repository Structure

```
PathFinder/
├── hact-net/                          # Core HACT-Net implementation
│   ├── core/
│   │   ├── generate_hact_graphs.py   # Generate HACT graph representations
│   │   ├── train.py                  # Model training script
│   │   ├── inference.py              # Model inference script
│   │   ├── dataloader.py             # Data loading utilities
│   │   └── config/                   # Configuration files for different models
│   ├── data/                          # Dataset directory (to be downloaded)
│   ├── checkpoints/                   # Saved model weights
│   └── environment.yml                # Conda environment specification
│
├── histocartography/                  # Graph-based computational pathology library
│   ├── histocartography/             # Main library code
│   ├── examples/                      # Usage examples
│   ├── environment.yml
│   └── requirements.txt
│
├── conda_env/                         # Additional environment configurations
├── screenshots/                       # Project documentation images
├── verify_env.py                      # Environment verification script
├── cvProjectPresentation.pdf          # Project presentation
└── README.md                          # This file
```

## Installation

### Prerequisites
- Python 3.7+
- CUDA 11.0+ (for GPU support, optional but recommended)
- Conda package manager

### Step 1: Clone Repository

```bash
git clone https://github.com/dik17sha/PathFinder.git
cd PathFinder
```

### Step 2: Set Up Environment

Create and activate a conda environment:

```bash
conda env create -f hact-net/environment.yml
conda activate hactnet
```

Or if you prefer the histocartography environment:

```bash
conda env create -f histocartography/environment.yml
conda activate histocartography
```

### Step 3: Verify Installation

```bash
python verify_env.py
```

This will verify that all required dependencies are properly installed. You should see:
```
=== Environment Check ===
✅ Run: python PathFinder/generate_hact_graphs.py
```

## Usage

### 1. Prepare Your Data

Download the **BRACS dataset** (Breast Cancer Histology Images):
- Register at: https://www.bracs.icar.cnr.it/
- Navigate to: Data Collection → Download → Regions of Interest Set
- Extract to a local directory

### 2. Generate HACT Graph Representations

This step processes raw histopathology images and generates graph representations:

```bash
cd hact-net/core

# Generate for training set
python generate_hact_graphs.py \
    --image_path <PATH-TO-BRACS>/BRACS/train/ \
    --save_path <SAVE-PATH>/hact-net-data

# Generate for validation set
python generate_hact_graphs.py \
    --image_path <PATH-TO-BRACS>/BRACS/val/ \
    --save_path <SAVE-PATH>/hact-net-data

# Generate for test set
python generate_hact_graphs.py \
    --image_path <PATH-TO-BRACS>/BRACS/test/ \
    --save_path <SAVE-PATH>/hact-net-data
```

**Output structure** (`hact-net-data/`):
```
hact-net-data/
├── cell_graphs/
│   ├── train/
│   ├── val/
│   └── test/
├── tissue_graphs/
│   ├── train/
│   ├── val/
│   └── test/
└── assignment_matrices/
    ├── train/
    ├── val/
    └── test/
```

### 3. Train Models

#### Train HACT-Net (Full Hierarchical Model)

```bash
python train.py \
    --cg_path <SAVE-PATH>/hact-net-data/cell_graphs/ \
    --tg_path <SAVE-PATH>/hact-net-data/tissue_graphs/ \
    --assign_mat_path <SAVE-PATH>/hact-net-data/assignment_matrices/ \
    --config_fpath ../data/config/bracs_hact.yml \
    --model_path ../checkpoints/ \
    --batch_size 8 \
    --epochs 60 \
    --learning_rate 0.0005 \
    --in_ram
```

#### Train Cell Graph Model Only

```bash
python train.py \
    --cg_path <SAVE-PATH>/hact-net-data/cell_graphs/ \
    --config_fpath ../data/config/cg_bracs_cggnn_7_classes_pna.yml \
    --model_path ../checkpoints/ \
    --batch_size 8 \
    --epochs 60 \
    --learning_rate 0.0005 \
    --in_ram
```

#### Train Tissue Graph Model Only

```bash
python train.py \
    --tg_path <SAVE-PATH>/hact-net-data/tissue_graphs/ \
    --config_fpath ../data/config/tg_bracs_tggnn_7_classes_pna.yml \
    --model_path ../checkpoints/ \
    --batch_size 8 \
    --epochs 60 \
    --learning_rate 0.0005 \
    --in_ram
```

### 4. Run Inference

Run inference with a trained model:

```bash
python inference.py \
    --cg_path <SAVE-PATH>/hact-net-data/cell_graphs/ \
    --tg_path <SAVE-PATH>/hact-net-data/tissue_graphs/ \
    --assign_mat_path <SAVE-PATH>/hact-net-data/assignment_matrices/ \
    --config_fpath ../data/config/bracs_hact.yml \
    --model_path ../checkpoints/<MODEL-ID>/model_best_val_accuracy.pt \
    --batch_size 1
```

Or use pre-trained models:

```bash
python inference.py \
    --cg_path <SAVE-PATH>/hact-net-data/cell_graphs/ \
    --tg_path <SAVE-PATH>/hact-net-data/tissue_graphs/ \
    --assign_mat_path <SAVE-PATH>/hact-net-data/assignment_matrices/ \
    --config_fpath ../data/config/bracs_hact.yml \
    --pretrained
```

## Model Performance

### Pretrained Model Results on BRACS Dataset

| Model | Accuracy | Weighted F1-Score |
|-------|----------|-------------------|
| Cell Graph (CG-GNN) | 58.1% | 56.7% |
| Tissue Graph (TG-GNN) | 58.6% | 57.8% |
| **HACT-Net** | **61.7%** | **61.5%** |

## Command Line Arguments

### `generate_hact_graphs.py`
- `--image_path`: Path to input histopathology images
- `--save_path`: Path to save generated graphs (default: `../data/`)

### `train.py`
- `--cg_path`: Path to cell graphs
- `--tg_path`: Path to tissue graphs
- `--assign_mat_path`: Path to assignment matrices
- `--config_fpath`: Path to model configuration file
- `--model_path`: Path to save trained model checkpoints
- `--batch_size`: Batch size for training (default: 1)
- `--epochs`: Number of training epochs (default: 10)
- `--learning_rate`: Learning rate (default: 0.01)
- `--in_ram`: Load data into RAM for faster training
- `--logger`: Experiment logging type ('mlflow' or 'none')

### `inference.py`
- `--cg_path`: Path to cell graphs
- `--tg_path`: Path to tissue graphs
- `--assign_mat_path`: Path to assignment matrices
- `--config_fpath`: Path to model configuration file
- `--model_path`: Path to trained model weights
- `--batch_size`: Batch size for inference (default: 1)
- `--pretrained`: Use pre-trained model weights

## Technical Details

### Graph Generation Pipeline

1. **Stain Normalization**: Vahadane algorithm normalizes color variations across images
2. **Nuclei Detection**: Detects individual cell nuclei using deep learning
3. **Feature Extraction**: Extracts deep features (512-dim ResNet34) around each nucleus
4. **Cell Graph Building**: Constructs k-NN graphs (k=5, 50px threshold) between nuclei
5. **Tissue Segmentation**: Segments tissue regions using superpixel analysis
6. **Tissue Graph Building**: Creates Region Adjacency Graphs (RAG) from superpixels
7. **Assignment Matrix**: Links cells to containing tissues

### Model Architecture

- **GNN Layer**: Polynomial Aggregation Networks (PNA) or Graph Isomorphism Networks (GIN)
- **Pooling**: Global sum pooling across graph nodes
- **Classification Head**: Fully connected layers with dropout
- **Output**: 7-class predictions (BRACS: Normal, PB, UDH, ADH, FEA, DCIS, IC)

## Dependencies

### Core Libraries
- **PyTorch**: Deep learning framework
- **DGL**: Deep Graph Library for GNNs
- **OpenCV**: Image processing
- **NumPy/Pandas**: Data manipulation
- **scikit-learn**: ML utilities

### Specialized Libraries
- **histocartography**: Graph-based computational pathology toolkit
- **MLflow**: Experiment tracking and model management

See `environment.yml` for complete dependency list and versions.

## Environment Verification

The `verify_env.py` script checks:
- Python version and path
- Core stack (NumPy, PyTorch, DGL, OpenCV)
- Histocartography components
- GPU availability (CUDA, MPS)

Run it to ensure all dependencies are correctly installed:

```bash
python verify_env.py
```

## Project Details

- **Authors**: Developed as a Computer Vision course project
- **Framework**: PyTorch + Deep Graph Library (DGL)
- **Dataset**: BRACS (Breast Cancer Histology Images)
- **Task**: Multi-class histopathological image classification
- **Reference**: Based on "Hierarchical Graph Representations in Digital Pathology" (Pati et al., 2021)

## Troubleshooting

### CUDA Out of Memory
- Reduce batch size: `--batch_size 1`
- Use `--in_ram` carefully; disable if memory issues persist
- Process images in smaller batches

### Image Processing Errors
- Check image format (must be PNG for BRACS dataset)
- Verify image dimensions are within bounds (50,000 - 50,000,000 pixels)
- Ensure stain normalization target image exists

### Graph Generation Failures
- Review warning messages for specific image failures
- Check nuclei detection succeeded (look for "Found X cells" debug message)
- Verify dataset directory structure matches expected format

## References

1. **Hierarchical Graph Representations in Digital Pathology**
   - Pati et al., Medical Image Analysis, 2021
   - arXiv: https://arxiv.org/abs/2102.11057

2. **HistoCartography: A Toolkit for Graph Analytics in Digital Pathology**
   - Jaume et al., MICCAI Workshop on Computational Pathology, 2021
   - GitHub: https://github.com/histocartography/histocartography

3. **BRACS Dataset**
   - Available at: https://www.bracs.icar.cnr.it/
   - Large-scale breast cancer histology dataset with 7 tumor types

## License

This project uses multiple libraries with their respective licenses. See LICENSE files in subdirectories.

## Contributing

For issues, questions, or contributions, please open a GitHub issue or submit a pull request.

## Contact

For questions about the project, please refer to the presentation in `cvProjectPresentation.pdf` or open an issue on GitHub.

---

**Last Updated**: May 2026  
**Status**: Active Development
