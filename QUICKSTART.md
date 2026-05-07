# GaitNet - Quick Start Guide

## Project Summary

GaitNet is a gait recognition system for identifying people by their walking patterns using the CASIA-B dataset. Developed for Introduction to AI (Semester 5).

## Quick Commands

### Setup
```bash
# Install dependencies
pip install -r requirements.txt

# Preprocess dataset
python pretreatment.py --input_path /path/to/raw --output_path ./cleaned_dataset --worker_num 4
```

### Training
```bash
# Train model (with caching for speed)
python train.py --cache True

# Train without caching (saves RAM)
python train.py --cache False
```

### Testing
```bash
# Evaluate model at iteration 55000
python test.py --iter 55000 --batch_size 1

# Generate detailed classification report
python report.py --iter 55000 --output_file results.txt
```

## Configuration

Edit [config.py](config.py) to adjust:
- Dataset path
- Number of subjects (pid_num)
- Batch size
- Learning rate
- Training iterations

## File Structure

| File/Folder | Purpose |
|------------|---------|
| `train.py` | Training script |
| `test.py` | Testing and evaluation |
| `report.py` | Generate classification reports |
| `pretreatment.py` | Dataset preprocessing |
| `config.py` | Configuration settings |
| `model/` | Neural network implementation |
| `cleaned_dataset/` | Preprocessed silhouettes (64x64) |
| `work/` | Training outputs and checkpoints |

## Expected Results

On CASIA-B (excluding identical-view cases):
- **Normal walking (NM)**: ~95%
- **With bag (BG)**: ~85%
- **With coat (CL)**: ~70%

## Troubleshooting

### Out of Memory
- Reduce `batch_size` in config.py
- Use `--cache False`
- Reduce `frame_num`

### Slow Training
- Use `--cache True`
- Increase GPU utilization
- Reduce `num_workers` if CPU-bound

### Poor Results
- Verify silhouettes are 64x64
- Check dataset preprocessing
- Ensure proper train/test split
- Train for more iterations

## Dataset Structure

```
cleaned_dataset/
├── 001/          # Subject ID
│   ├── nm-01/    # Normal walking, sequence 1
│   ├── nm-02/    # Normal walking, sequence 2
│   ├── ...
│   ├── bg-01/    # With bag, sequence 1
│   ├── bg-02/    # With bag, sequence 2
│   ├── cl-01/    # With coat, sequence 1
│   └── cl-02/    # With coat, sequence 2
├── 002/
└── ...
```

## Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `pid_num` | 90 | Number of training subjects |
| `batch_size` | (4, 8) | P subjects, M samples each |
| `frame_num` | 30 | Frames per sequence |
| `total_iter` | 55000 | Training iterations |
| `lr` | 1e-4 | Learning rate |
| `margin` | 0.2 | Triplet loss margin |

## Model Architecture

**SetNet** components:
1. Set Pooling Layers (frame-level features)
2. Global Layers (temporal aggregation)
3. Horizontal Pyramid Pooling (spatial features)
4. Triplet Loss (metric learning)

## Notes

- Subject #5 in CASIA-B is incomplete and excluded
- Model is permutation-invariant (frame order doesn't matter)
- Supports variable-length input sequences
- Works across multiple viewing angles

## Citation

If using this code for academic purposes, please properly cite the original GaitSet/GaitNet papers and acknowledge this implementation.

---

For detailed information, see [README.md](README.md)
