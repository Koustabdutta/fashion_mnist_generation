# Variational Autoencoder (VAE) on Fashion-MNIST — Full Analysis & Visualization

A PyTorch implementation of a Variational Autoencoder (VAE) trained on the Fashion-MNIST dataset.
This repository trains a 2-D latent VAE, analyzes the learned latent space, trains a simple classifier on latent vectors, computes reconstruction quality metrics (SSIM / PSNR / MSE), and produces publication-quality visualizations (loss curves, latent scatter, reconstructions, generated samples, interpolation, per-class latent KDEs, ROC / confusion matrix, etc.).

---

# Features

* Train a fully-connected VAE (encoder + decoder) on Fashion-MNIST.
* 2D latent space for visualization and interactive inspection.
* Tracks reconstruction + KL losses and plots them.
* Computes SSIM, PSNR, and MSE for reconstructions.
* Trains a RandomForest classifier on the latent representations and reports classification metrics and ROC-AUC.
* Saves model weights and multiple visualization PNGs for reporting.
* Robust image-shape handling and fixed subplot indexing (no `ValueError: num must be an integer ...`).

---

# Files produced by the code

(These are example filenames produced by the notebook/script. Adjust if your code uses different names.)

* `fashion_vae_model.pth` — trained model weights
* `fashion_generated_samples.png` — grid of random decoded samples from latent space
* `fashion_interpolation.png` — interpolation sequence between two latent vectors
* `fashion_complete_analysis.png` — main multi-panel summary figure (losses, latent scatter, reconstructions, confusion matrix, ROC)
* `fashion_latent_space_per_class.png` — per-class latent KDE/scatter plots
* `fashion_ssim_distribution.png`, `fashion_psnr_distribution.png` — reconstruction quality histograms
* `Fashion.ipynb` — the Jupyter notebook (your working notebook)

---

# Quick Start

## Requirements

Recommended: a machine with CUDA if you want faster training. The script auto-detects device.

Install with pip:

```bash
pip install torch torchvision numpy matplotlib seaborn scikit-learn scikit-image scipy
```

Or create a conda environment:

```bash
conda create -n vae-fashion python=3.10
conda activate vae-fashion
pip install torch torchvision numpy matplotlib seaborn scikit-learn scikit-image scipy
```

## Run the notebook / script

Open the notebook:

```bash
jupyter lab Fashion.ipynb
# or
jupyter notebook Fashion.ipynb
```

If you convert the notebook to a script (e.g. `train_fashion_vae.py`):

```bash
python train_fashion_vae.py
```

During execution, the notebook prints training progress and saves visualizations at the end.

---

# Core configuration (editable)

Top of the script/notebook contains hyperparameters you can adjust:

```python
BATCH_SIZE = 128
LATENT_DIM = 2          # keep 2 for visualization; increase for capacity
HIDDEN_DIM = 400
LEARNING_RATE = 1e-3
EPOCHS = 20
INPUT_DIM = 784         # 28x28 images flattened
sample_size = 1000      # number of samples for SSIM/PSNR/MSE computation
```

---

# What the notebook does (high level)

1. Loads Fashion-MNIST (`torchvision.datasets.FashionMNIST`) and prepares DataLoaders.
2. Defines a fully-connected VAE:

   * Encoder → `fc_mu`, `fc_logvar`
   * Reparameterization trick
   * Decoder → reconstructs 28×28 images with `sigmoid` output
3. Trains with BCE reconstruction (summed) + KLD term.
4. Extracts the `mu` (mean) vectors as latent representations for the test set.
5. Trains a `RandomForestClassifier` on those latent vectors and evaluates accuracy, precision, recall, F1, and ROC-AUC.
6. Computes reconstruction metrics (SSIM, PSNR, MSE) robustly with shape handling.
7. Saves multiple visualization PNGs:

   * Training & test loss curves
   * Latent space scatter colored by class
   * Random generated samples
   * Latent interpolation
   * Confusion matrix and ROC curves
   * Per-class latent KDE visualizations
   * SSIM / PSNR histograms

---

# Usage tips & troubleshooting

* **GPU**: If CUDA is available your code will use it automatically. Verify via `torch.cuda.is_available()`.
* **Subplot errors**: The notebook uses safe subplot indexing and places generated samples and interpolations in their own figures to prevent invalid indices (fixes `ValueError: num must be an integer with 1 <= num <= ...`).
* **SSIM/PSNR shape errors**: Ensure images fed to metrics are 2D `(28,28)` arrays and values are in `[0,1]`. The included helper function handles `(N,1,28,28)` or `(N,784)`.
* **Reproducibility**: For reproducible runs set seeds:

```python
import random, numpy as np, torch
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
```

* **Improve reconstructions**: Try a convolutional VAE (ConvVAE) or increase model capacity / training epochs.

---

# Ideas to extend

* Replace fully-connected VAE with convolutional encoder/decoder for better reconstruction fidelity (ConvVAE).
* Increase `LATENT_DIM` to >2 for more expressive latent space; visualize with t-SNE or UMAP.
* Build a conditional VAE (CVAE) conditioning on class labels to generate class-specific images.
* Create a Streamlit / Flask app to interactively sample and interpolate in the latent space.
* Fine-tune the training objective (e.g., beta-VAE by scaling KLD).

---

# Results & Interpretation

After training for `EPOCHS=20` you will get:

* Reconstruction metrics (SSIM, PSNR, MSE) printed to console.
* Classification metrics (accuracy, precision, recall, F1) for the RandomForest trained on latent vectors.
* Saved visualizations (PNG files) for inclusion in reports or README.

Exact numbers depend on random initialization, model architecture, and hyperparameters.

---

# Example `requirements.txt`

```
torch
torchvision
numpy
matplotlib
seaborn
scikit-learn
scikit-image
scipy
```

---

# License

This project is released under the **MIT License**. Add a `LICENSE` file if you want to publish publicly.

---
