# Bayesian Deep Learning Framework for Pesticide Transport Modeling

This repository provides a **demonstration version** of the Bayesian deep learning framework described in the paper:

**"Bayesian deep learning framework for pesticide transport modeling with uncertainty quantification"**

## Overview

This framework combines:
- Deterministic neural network baseline
- MC Dropout for epistemic uncertainty
- Deep Ensemble for combined uncertainty
- Temperature scaling for calibration
- SHAP-based interpretability
- Probabilistic risk assessment

## Demo Version Notice

⚠️ **This is a simplified demonstration version**

- Uses **600 sample data points** (500 training + 100 test) for quick demonstration
- The complete dataset contains large-scale simulations over 365 days with extensive parameter sweeps
- Model architecture is simplified for demonstration purposes
- Results may differ from those reported in the paper

📧 **For the complete dataset and COMSOL model**, please contact the corresponding author at: qupengfeiyt@163.com

## Repository Structure

```
Bayesian-Pesticide-Transport/
├── README.md              # This file
├── requirements.txt       # Python dependencies
├── demo_data.csv         # Sample dataset (600 points)
├── demo.py               # Main demonstration script
└── demo_notebook.ipynb   # Jupyter notebook (optional)
```

## Installation

### Requirements
- Python 3.8+
- PyTorch 1.10+
- NumPy, Pandas, Matplotlib
- scikit-learn
- SHAP

### Install dependencies

```bash
pip install -r requirements.txt
```

## Quick Start

Run the demonstration script:

```bash
python demo.py
```

This will:
1. Load the sample dataset
2. Train three models (Deterministic, MC Dropout, Deep Ensemble)
3. Perform uncertainty calibration
4. Generate SHAP interpretability analysis
5. Compute risk assessment metrics
6. Save visualization results

## Dataset Format

The demo dataset (`demo_data.csv`) contains:
- **Input features (30)**: Soil parameters, reaction rates, hydraulic properties
- **Spatial coordinates (2)**: r (radial), z (depth)
- **Temporal coordinate (1)**: t (time in days)
- **Target variables (3)**: c_a (aldicarb), c_asx (sulfoxide), c_asn (sulfone)

## Model Architecture

- **Three-branch neural network**: Separate processing for parameters, spatial, and temporal features
- **MC Dropout**: 100 Monte Carlo samples during inference
- **Deep Ensemble**: 8 independent models with different initializations
- **Calibration**: Temperature scaling for uncertainty adjustment

## Citation

If you use this code, please cite:

```
[Paper citation will be added upon publication]
```

## License

This code is provided for research purposes only.

## Contact

- **Corresponding Author**: Pengfei Qu
- **Email**: qupengfeiyt@163.com
- **Affiliation**: School of Management Science and Engineering, Shandong Technology and Business University

