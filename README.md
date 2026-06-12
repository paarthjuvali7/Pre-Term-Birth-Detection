# 🤰 Preterm Birth Prediction using EHG Signals & 1D CNN

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-blue?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white"/>
  <img src="https://img.shields.io/badge/Keras-Deep%20Learning-D00000?style=for-the-badge&logo=keras&logoColor=white"/>
  <img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white"/>
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge"/>
</p>

<p align="center">
  A deep learning pipeline for early preterm birth risk classification using raw uterine Electrohysterogram (EHG) signals and a 1D Convolutional Neural Network.
</p>

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Dataset](#-dataset)
- [Pipeline](#-pipeline)
- [Model Architecture](#-model-architecture)
- [Results](#-results)
- [Installation](#-installation)
- [Usage](#-usage)
- [Limitations & Future Work](#-limitations--future-work)
- [Tech Stack](#-tech-stack)
- [License](#-license)

---

## 🧠 Overview

Preterm birth (delivery before 37 weeks of gestation) is a leading cause of neonatal mortality worldwide. Early and accurate prediction is critical for clinical intervention. This project explores a **non-invasive, signal-based approach** using **Electrohysterogram (EHG)** recordings — electrical signals from uterine muscle activity — to distinguish between term and preterm pregnancies.

A **1D Convolutional Neural Network (CNN)** is trained end-to-end on preprocessed EHG signal segments, bypassing the need for manual feature engineering.

---

## 📁 Dataset

| Property | Detail |
|---|---|
| **Name** | Term-Preterm EHG Dataset with Tocogram (TPEHGT) |
| **Source** | [PhysioNet v1.0.0](https://physionet.org/content/tpehgt/1.0.0/) |
| **Total Records** | 31 (26 pregnant, 5 non-pregnant) |
| **Usable Records** | 26 (non-pregnant records excluded — no valid label) |
| **Classes** | `Term` (t), `Preterm` (p) |
| **Format** | WFDB `.dat` / `.hea` / `.atr` |
| **Sampling Rate** | 20 Hz |

> The 5 non-pregnant records (`tpehgt_n001` to `tpehgt_n005`) were excluded as they carry no term/preterm label and would confuse the classifier.

---

## 🔧 Pipeline

```
Raw WFDB Records
       │
       ▼
  Signal Loading (wfdb)
       │
       ▼
  Preprocessing
  ├── 60 Hz Notch Filter    (power line noise removal)
  ├── Bandpass Filter       (0.1 – 4 Hz, EHG range)
  └── Z-Score Normalization (per signal)
       │
       ▼
  Sliding Window Segmentation
  ├── Window Size : 3000 samples (150 sec @ 20 Hz)
  └── Step Size   : 1500 samples (50% overlap)
       │
       ▼
  Label Encoding + Train/Test Split (80/20, stratified)
       │
       ▼
  1D CNN Training (30 epochs)
       │
       ▼
  Evaluation (Accuracy, Classification Report, Confusion Matrix)
```

**Total Segments Generated:** 572

---

## 🏗️ Model Architecture

```
Input Shape: (512, 1)  [resampled for CNN compatibility]

┌─────────────────────────────────────────────────┐
│  Conv1D(32, kernel=7) → BatchNorm → MaxPool(2)  │
│  Conv1D(64, kernel=5) → BatchNorm → MaxPool(2)  │
│  Conv1D(128, kernel=3) → BatchNorm → MaxPool(2) │
│  Flatten                                         │
│  Dense(128, relu) → Dropout(0.5)                │
│  Dense(1, sigmoid)   ← Binary Output            │
└─────────────────────────────────────────────────┘

Total Parameters : ~1,035,841 (3.95 MB)
Optimizer        : Adam (lr=0.001)
Loss             : Binary Crossentropy
Epochs           : 30  |  Batch Size : 32
```

---

## 📊 Results

| Metric | Value |
|---|---|
| **Test Accuracy** | 100% |
| **Precision** | 1.00 |
| **Recall** | 1.00 |
| **F1-Score** | 1.00 |

> ⚠️ **Important Caveat:** The 100% test accuracy is likely inflated due to **data leakage** — overlapping windows from the same patient may appear in both train and test sets. A proper **patient-level (subject-independent) split** is required for clinically meaningful evaluation. This notebook serves as a baseline pipeline demonstration.

---

## ⚙️ Installation

**Prerequisites:** Python 3.8+

```bash
# Clone the repository
git clone https://github.com/your-username/preterm-ehg-cnn.git
cd preterm-ehg-cnn

# Install dependencies
pip install wfdb tensorflow scikit-learn matplotlib seaborn pandas numpy scipy
```

---

## 🚀 Usage

1. **Download the dataset** from [PhysioNet](https://physionet.org/content/tpehgt/1.0.0/) and save the ZIP file locally.

2. **Update the path** in the notebook:
   ```python
   zip_path = r"path/to/term-preterm-ehg-dataset-with-tocogram-1.0.0.zip"
   ```

3. **Run the notebook** cell by cell:
   ```bash
   jupyter notebook Untitled2.ipynb
   ```

---

## ⚠️ Limitations & Future Work

**Current Limitations**
- Very small dataset (26 usable patients) — high risk of overfitting
- Overlapping windows cause data leakage between train/test splits
- Only the first EHG channel is used; multi-channel input is unexplored
- No hyperparameter tuning or cross-validation

**Planned Improvements**
- [ ] Patient-level leave-one-out or k-fold cross-validation
- [ ] Multi-channel signal input (all EHG + tocogram channels)
- [ ] Frequency-domain features (power spectral density, wavelet transform)
- [ ] LSTM / Transformer architectures for temporal modeling
- [ ] Class imbalance handling (SMOTE, weighted loss)
- [ ] Explainability with Grad-CAM on 1D signals

---

## 🛠️ Tech Stack

| Library | Purpose |
|---|---|
| `wfdb` | Reading PhysioNet WFDB format records |
| `NumPy / SciPy` | Signal processing, filtering, resampling |
| `Pandas` | Data structuring |
| `Matplotlib / Seaborn` | Visualization & EDA |
| `scikit-learn` | Label encoding, train/test split, evaluation |
| `TensorFlow / Keras` | 1D CNN model definition and training |

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

The dataset is provided by PhysioNet under its own [usage terms](https://physionet.org/content/tpehgt/1.0.0/).

---

## 🙏 Acknowledgements

- **Dataset:** Fele-Žorž et al. (2018) — *"A comparison of various linear and non-linear signal processing techniques to separate uterine EMG records of term and pre-term delivery groups"*, PLOS ONE. [DOI: 10.1371/journal.pone.0202125](https://doi.org/10.1371/journal.pone.0202125)
- **Platform:** [PhysioNet](https://physionet.org/) for open-access clinical signal datasets

---

<p align="center">Made with ❤️ for maternal health research</p>
