# ChiDFM: Chiral-aware Discrete Flow Matching for Molecular Generation

<p align="center">
  <img src="img/main.png" width="800"/>
</p>

**ChiDFM** is a graph-based molecular generative model that jointly models topology and stereochemistry within a unified discrete flow matching framework. It integrates stereochemical configuration (R/S) as a first-class generative variable and architecturally guarantees enantiomeric consistency — negating the condition exactly swaps R/S generation probabilities, without contrastive losses or data augmentation.

---

## Installation

### Environment Setup

```bash
conda env create -f environment.yaml
conda activate chidfm
pip install -e .

# Compile orca (required for graph orbit statistics)
cd src/analysis/orca
g++ -O2 -std=c++11 -o orca orca.cpp
cd ../../..
```

### Key Dependencies

- Python 3.9, PyTorch 2.4.0, PyTorch Geometric 2.3.1
- PyTorch Lightning 2.0.4, RDKit 2023.03.2, Hydra 1.3.2

---

## Datasets

| Dataset | Size | Stereo | Condition | Purpose |
|---------|------|--------|-----------|---------|
| **CMCDS** | 7K | R/S labels | ECD spectrum | Conditional chiral generation |
| **CMCDS-Imb** | 2.5K | R:S = 70:30 | -- | Unconditional chiral generation |
| **MOSES** | 1.9M | -- | -- | Topological generation benchmark |
| **QM9** | 134K | -- | -- | Topological generation benchmark |

Place datasets under the `data/` directory. QM9 and MOSES will be automatically downloaded on first run. CMCDS should be prepared following instructions in `configs/dataset/cmcds.yaml`.

---

## Pre-trained Checkpoints

We provide pre-trained checkpoints in the `checkpoints/` directory:

| Checkpoint | Dataset | Description |
|-----------|---------|-------------|
| `checkpoints/cmcds_full.ckpt` | CMCDS | Full model (conditional chiral generation) |
| `checkpoints/cmcds_imb.ckpt` | CMCDS-Imb | Unconditional chiral generation (R:S = 70:30) |
| `checkpoints/moses.ckpt` | MOSES | Topological generation |
| `checkpoints/qm9.ckpt` | QM9 | Topological generation |

---

## Quick Start: Evaluate with Pre-trained Checkpoints

### Sample from CMCDS Checkpoint

```bash
bash scripts/sample_from_ckpt.sh checkpoints/cmcds_full.ckpt 500 500 0
# Usage: sample_from_ckpt.sh <ckpt_path> [n_samples] [sample_steps] [gpu_id]
```

### MOSES Benchmark Evaluation

```bash
# Generate molecules and compute metrics (Valid, Unique, Novelty, Filters, SNN, Scaf)
bash scripts/run_eval_moses.sh checkpoints/moses.ckpt 10000 0

# Compute FCD using official MOSES package (requires separate 'moses' conda env)
conda activate moses
python scripts/calc_fcd_moses.py --gen_file eval_results/eval_moses/generated_smiles.txt
```

---

## Training from Scratch

### CMCDS (Conditional Chiral Generation)

```bash
# Single GPU
bash scripts/train_cmcds.sh <gpu_id>

# Multi-GPU DDP
bash scripts/train_cmcds_multi_gpu.sh
```

### CMCDS-Imb (Unconditional Chiral Generation, R:S = 70:30)

Training uses the same scripts with the `cmcds_imb` experiment config:

```bash
python src/main.py +experiment=cmcds_imb general.wandb=disabled
```

### MOSES / QM9 (Topological Generation)

```bash
# MOSES
bash scripts/train_moses.sh <gpu_id>
bash scripts/train_moses_multi_gpu.sh

# QM9
bash scripts/train_qm9.sh <gpu_id>
```

---

## Project Structure

```
ChiDFM/
├── src/
│   ├── main.py                          # Training entry point
│   ├── chiral_discrete_flow_model.py    # Core model (PyTorch Lightning)
│   ├── models/
│   │   ├── transformer_model.py         # XESy Transformer (4-channel)
│   │   ├── chiral_stereo_head.py        # Parity-structured stereo head
│   │   └── clg_module.py               # Chiral Latent Gating module
│   ├── datasets/                        # Dataset implementations
│   ├── flow_matching/                   # Discrete flow matching
│   └── metrics/                         # Evaluation metrics
├── configs/                             # Hydra configuration files
│   ├── dataset/                         # Dataset configs (CMCDS, MOSES, QM9)
│   └── experiment/                      # Experiment configs + ablations
├── scripts/                             # Training & evaluation scripts
├── checkpoints/                         # Pre-trained model checkpoints
├── img/                                 # Figures
├── environment.yaml                     # Conda environment
├── requirements.txt                     # pip dependencies
└── setup.py                             # Package setup
```

---

## Citation

```bibtex
@article{cui2026chidfm,
  title     = {ChiDFM: Chiral-aware Discrete Flow Matching for Molecular Generation},
  author    = {Cui, Shanyuan},
  year      = {2026},
}
```

## Acknowledgements

ChiDFM is built upon the following excellent works:

- [DeFoG](https://github.com/qym7/DeFoG) — Discrete Flow Matching for Graph Generation
- [DiGress](https://github.com/cvignac/DiGress) — Discrete Denoising Diffusion for Graph Generation
- [Discrete Flow Models](https://github.com/andrew-cr/discrete_flow_models)

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
