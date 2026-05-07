# GaitNet: Gait Recognition using Deep Learning

A deep learning-based gait recognition system implemented as part of an Introduction to AI course project (Semester 5). This project implements a Set-based neural network architecture for person identification through gait analysis using the CASIA-B dataset.

## 🎯 Project Overview

GaitNet is a PyTorch implementation of a gait recognition system that identifies individuals based on their walking patterns. The model uses silhouette sequences and employs a set-based approach, making it robust to variations in viewpoint, walking conditions, and sequence length.

### Key Features

- **Flexible Input**: Accepts variable-length sequences of silhouettes
- **View-invariant**: Works across different camera viewpoints (0°-180°)
- **Condition-robust**: Handles different walking conditions (normal, carrying bag, wearing coat)
- **Set-based Architecture**: Order-invariant processing of frame sequences
- **High Accuracy**: Achieves competitive performance on CASIA-B dataset

## 📊 Dataset

This project uses the **CASIA-B Gait Database**, which contains:
- 124 subjects
- 11 viewing angles (0°, 18°, 36°, ..., 180°)
- 3 walking conditions:
  - `nm` (normal): 6 sequences per subject
  - `bg` (with bag): 2 sequences per subject  
  - `cl` (with coat): 2 sequences per subject

## 🛠️ Technical Stack

- **Python 3.6+**
- **PyTorch 0.4+**
- **CUDA 9.0+** (for GPU acceleration)
- **cuDNN 7.0+**
- Additional libraries: NumPy, OpenCV, scikit-learn

## 📋 Prerequisites

```bash
# Python environment
Python 3.6 or higher
PyTorch 0.4 or higher
CUDA-capable GPU (recommended)

# Required packages
numpy
torch
torchvision
opencv-python
scikit-learn
imageio
```

## 🚀 Getting Started

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/AbdullahFormal/GaitRecognition.git
cd GaitRecognition

# Install dependencies
pip install torch torchvision numpy opencv-python scikit-learn imageio

# Verify CUDA installation (optional but recommended)
python -c "import torch; print(torch.cuda.is_available())"
```

### 2. Dataset Preparation

**Step 1: Download CASIA-B Dataset**
- Download the CASIA-B dataset from the official source
- Extract to a directory of your choice

**Step 2: Organize Directory Structure**
```
dataset/
├── 001/
│   ├── bg-01/
│   │   └── 000/, 018/, 036/, ...
│   ├── cl-01/
│   └── nm-01/
├── 002/
└── ...
```

**Step 3: Preprocess Silhouettes**
```bash
python pretreatment.py \
    --input_path /path/to/raw/dataset \
    --output_path /path/to/cleaned_dataset \
    --worker_num 4
```

This will:
- Cut and align silhouettes
- Resize to 64x64 pixels
- Save processed data to `cleaned_dataset/`

### 3. Configuration

Edit `config.py` to set your paths:

```python
conf = {
    "WORK_PATH": "./work",  # Output directory
    "data": {
        'dataset_path': "./cleaned_dataset",  # Preprocessed data
        'pid_num': 90,  # Number of subjects for training
    },
    "model": {
        'batch_size': (4, 8),  # (P, M): P subjects, M samples each
        'total_iter': 55000,
        'frame_num': 30,
    }
}
```

### 4. Training

```bash
# Train with cached data (faster, requires more RAM)
python train.py --cache True

# Train without caching
python train.py --cache False
```

Training outputs:
- Model checkpoints → `work/checkpoint/`
- Training logs → Console output
- Dataset partitions → `work/partition/`

### 5. Testing

```bash
# Test a trained model
python test.py --iter 55000 --batch_size 1 --cache False
```

Output metrics:
- Rank-1 accuracy (including identical-view cases)
- Rank-1 accuracy (excluding identical-view cases)
- Per-angle breakdown (NM, BG, CL conditions)

### 6. Generate Classification Report

```bash
python report.py --iter 55000 --output_file classification_report.txt
```

## 📁 Project Structure

```
GaitNet/
├── config.py              # Configuration settings
├── train.py               # Training script
├── test.py                # Testing and evaluation
├── report.py              # Generate classification report
├── pretreatment.py        # Data preprocessing
├── model/
│   ├── initialization.py  # Model initialization
│   ├── model.py          # Main model class
│   ├── network/          # Neural network architectures
│   │   ├── gaitnet.py    # SetNet architecture
│   │   ├── triplet.py    # Triplet loss
│   │   └── basic_blocks.py
│   └── utils/            # Utility functions
│       ├── data_loader.py
│       ├── data_set.py
│       ├── sampler.py
│       └── evaluator.py
├── cleaned_dataset/       # Preprocessed silhouettes
└── work/                  # Training outputs
    ├── checkpoint/        # Model checkpoints
    └── partition/         # Train/test splits
```

## 🧠 Model Architecture

**SetNet** - A set-based convolutional neural network:
1. **Set Pooling Layers**: Extract frame-level features
2. **Horizontal Pyramid Pooling**: Capture spatial information at multiple scales
3. **Triplet Loss**: Learn discriminative embeddings for person identification

The architecture is permutation-invariant, handling variable-length input sequences.

## 📈 Results

Example performance on CASIA-B (excluding identical-view cases):
- Normal walking (NM): ~95%+
- With bag (BG): ~85%+
- With coat (CL): ~70%+

*Note: Actual results depend on training configuration and dataset splits*

## 🎓 Academic Context

- **Course**: Introduction to Artificial Intelligence
- **Semester**: 5
- **Project Type**: Code-along and experimentation
- **Dataset**: CASIA-B Gait Database

## 🔧 Troubleshooting

**CUDA Out of Memory**
- Reduce batch_size in `config.py`
- Reduce frame_num
- Use `--cache False` during training

**Slow Training**
- Enable caching: `--cache True`
- Increase `num_workers` in config
- Ensure CUDA is properly configured

**Poor Accuracy**
- Verify dataset preprocessing
- Check that silhouettes are 64x64
- Ensure proper train/test split

## 📝 License

This is an academic project created for educational purposes.

## 🙏 Acknowledgments

- CASIA-B Gait Database creators
- Original GaitSet/GaitNet research papers
- Course instructors and teaching assistants

## �‍💻 Author

**Abdullah Formal**
- GitHub: [@AbdullahFormal](https://github.com/AbdullahFormal)
- Email: mabdullahformal@gmail.com
- Repository: [GaitRecognition](https://github.com/AbdullahFormal/GaitRecognition)

## 📧 Contact

For questions or discussions about this implementation, please open an issue in the [GitHub repository](https://github.com/AbdullahFormal/GaitRecognition/issues).

---

**Note**: This project was developed as part of academic coursework for learning purposes. The implementation follows established gait recognition techniques adapted for the CASIA-B dataset. 
python pretreatment.py --input_path='root_path_of_raw_dataset' --output_path='root_path_for_output'
```
- `--input_path` **(NECESSARY)** Root path of raw dataset.
- `--output_path` **(NECESSARY)** Root path for output.
- `--log_file` Log file path. #Default: './pretreatment.log'
- `--log` If set as True, all logs will be saved. 
Otherwise, only warnings and errors will be saved. #Default: False
- `--worker_num` How many subprocesses to use for data pretreatment. Default: 1

### Configuration 

In `config.py`, you might want to change the following settings:
- `dataset_path` **(NECESSARY)** root path of the dataset 
(for the above example, it is "gaitdata")
- `WORK_PATH` path to save/load checkpoints
- `CUDA_VISIBLE_DEVICES` indices of GPUs

### Train
Train a model by
```bash
python train.py
```
- `--cache` if set as TRUE all the training data will be loaded at once before the training start.
This will accelerate the training.
**Note that** if this arg is set as FALSE, samples will NOT be kept in the memory
even they have been used in the former iterations. #Default: TRUE

### Evaluation
Evaluate the trained model by
```bash
python test.py
```
- `--iter` iteration of the checkpoint to load. #Default: 80000
- `--batch_size` batch size of the parallel test. #Default: 1
- `--cache` if set as TRUE all the test data will be loaded at once before the transforming start.
This might accelerate the testing. #Default: FALSE

It will output Rank@1 of all three walking conditions. 
Note that the test is **parallelizable**. 
To conduct a faster evaluation, you could use `--batch_size` to change the batch size for test.