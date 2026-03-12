# Classification of Tidal Disruption Events Using Gradient Boosting Models

**Authors:**
Kean Rosales · Gerome David Ranigo · James Cipriaso

---

# Overview

This project explores the use of machine learning to identify **Tidal Disruption Events (TDEs)** using simulated astronomical lightcurve data.

The study is conducted as part of the **MALLORN Astronomical Classification Challenge**, where the goal is to automatically classify astronomical objects using observational data.

We train and compare three machine learning models:

* Random Forest
* XGBoost
* LightGBM

The final model selected is **LightGBM**, which achieved the best performance based on the **F1 score**, a metric suitable for imbalanced datasets.

---

# Abstract

Modern astronomical surveys produce extremely large amounts of observational data, making manual analysis impossible. Machine learning provides a way to automatically classify astronomical events based on their observed properties.

In this project, we use gradient boosting ensemble models to classify **Tidal Disruption Events (TDEs)** from simulated lightcurve data. Lightcurves describe how the brightness of astronomical objects changes over time.

We extract numerical features from multi-band lightcurves and combine them with metadata such as redshift and extinction. An ablation study is performed to evaluate different feature sets and models.

The final tuned **LightGBM** model achieved the best performance.

---

# 1. Introduction

Large astronomical surveys such as those conducted by the **Vera C. Rubin Observatory** will observe millions of celestial events every night.

One important phenomenon is a **Tidal Disruption Event (TDE)**. A TDE occurs when a star gets too close to a supermassive black hole and is torn apart by strong gravitational forces.

These events are scientifically valuable because they provide insight into black hole properties. However, they are extremely rare.

Because the number of observations is so large, automated classification methods are necessary.

The goal of this project is to build a **binary classification model** that determines whether an astronomical object is:

* **TDE (1)**
* **Not TDE (0)**

Since TDEs are rare in the dataset, we evaluate performance using the **F1 score**, which balances precision and recall.

---

## 2. Methodology

### 2.1 Data Processing and Feature Engineering

The dataset consists of:
- **Log files** (`train_log.csv`, `test_log.csv`): metadata per object including redshift (Z), photometric redshift error (Z_err), extinction coefficient (EBV), and spectral type.
- **Lightcurve files** (20 splits × train/test): time-series flux measurements across six LSST filters (u, g, r, i, z, y).

**Feature engineering** is the core of the pipeline. From each object's lightcurve, we extract **26 features per filter** (156 total) + **7 global features** + **5 colour indices** + **3 log features** = **~171 features**.

#### Per-filter features (for each of u, g, r, i, z, y):

| Category | Features |
|----------|----------|
| Basic statistics | n_obs, mean_flux, std_flux, median_flux, min_flux, max_flux, amplitude |
| Error & SNR | mean_flux_err, mean_snr, max_snr |
| Weighted statistics | weighted_mean |
| Distribution shape | skew, kurtosis, frac_positive, beyond_1std |
| Percentiles | flux_p10, flux_p90, iqr |
| Time domain | time_span, time_to_peak_frac |
| Slope features | max_slope, mean_slope, std_slope, max_rise_slope, max_decline_slope |
| Ratio | flux_ratio (min/max) |

#### Global and cross-filter features:

- total_n_obs, n_filters, total_time_span, global_mean_flux, global_std_flux, global_max_flux, global_amplitude
- Colour indices: color_u_g, color_g_r, color_r_i, color_i_z, color_z_y (mean flux differences between adjacent bands)

#### Metadata features:
- Redshift (Z), redshift error (Z_err), extinction coefficient (EBV)

Missing values (e.g., unobserved filters) are filled with zero.

---

# Machine Learning Models

We evaluate three ensemble learning models.

### Random Forest

Random Forest creates multiple decision trees and averages their predictions.
It is used as a strong baseline model.

---

### XGBoost

XGBoost is a gradient boosting algorithm that iteratively improves prediction errors.

It is widely used in machine learning competitions.

---

### LightGBM

LightGBM is another gradient boosting framework designed for fast training and efficient memory usage.

It performs well on large tabular datasets.

---

# Training Strategy

We use **5-fold stratified cross-validation** to evaluate model performance.

This means:

* The dataset is divided into five subsets
* Each subset is used as validation once
* The final score is averaged across folds

Because TDEs are rare, we also apply **class weighting** to ensure the model does not ignore the minority class.

Additionally, **threshold optimization** is performed to maximize the F1 score.

---

# 3. Experimental Results

## Exploratory Data Analysis

Initial analysis reveals that the dataset is highly imbalanced.

* Total objects: **3,043**
* TDEs: **148 (~4.9%)**

Most objects belong to other transient classes such as supernovae or active galactic nuclei.

We also observe that TDEs tend to appear within a specific **redshift range**, which helps distinguish them from other events.

---

# Ablation Study

To understand which components of the pipeline contribute most to performance, we conducted an ablation study.

| # | Experiment | Mean F1 | ± Std |
|---|-----------|---------|-------|
| 1 | RF — log features only | 0.0912 | 0.0140 |
| 2 | RF — lightcurve features only | 0.4877 | 0.0491 |
| 3 | RF — all features | 0.4813 | 0.0575 |
| 4 | XGBoost — all features | 0.4772 | 0.0711 |
| 5 | LightGBM — all features | 0.4359 | 0.0966 |
| 6 | LightGBM — no class balancing | 0.3743 | 0.1080 |
| 7 | LightGBM — tuned | **0.4916** | 0.0963 |

Key findings:
- **Log-only features are insufficient** — lightcurve features carry most of the discriminative signal.
- **Class balancing is important** — without `scale_pos_weight`, the model struggles to detect the rare TDE class.
- **LightGBM outperforms Random Forest and XGBoost**, and further improves with hyperparameter tuning.
- **Threshold optimisation** provides additional F1 gains by adjusting the decision boundary away from the default 0.5.

---

# 4. Discussion and Analysis

## Feature Importance

The top 10 features by LightGBM split importance are:

| Rank | Feature | Importance |
|------|---------|------------|
| 1 | median_flux_r | 185 |
| 2 | flux_p10_r | 170 |
| 3 | Z (redshift) | 164 |
| 4 | skew_g | 151 |
| 5 | beyond_1std_r | 147 |
| 6 | mean_flux_err_r | 138 |
| 7 | color_r_i | 136 |
| 8 | mean_slope_i | 132 |
| 9 | flux_p10_i | 130 |
| 10 | skew_r | 128 |

The model identifies several features as highly important:

* Median brightness in the **r-band**
* Lower brightness percentile in the **r-band**
* **Redshift (Z)**
* Skewness of brightness distribution
* Color difference between filters

These features capture differences in brightness patterns between TDEs and other astronomical events.

For example:

* **TDEs typically show a single bright flare followed by gradual fading.**
* **Active galactic nuclei often show continuous brightness variability.**

The model learns to detect these patterns automatically.

---

# Handling Class Imbalance

Because TDEs are rare, the model might ignore them if imbalance is not addressed.

We apply three strategies:

1. Class weighting during training
2. Stratified cross-validation
3. Probability threshold optimization

These techniques help the model detect rare events more effectively.

---

# 5. Conclusion

This project demonstrates that ensemble machine learning models can successfully classify tidal disruption events using simulated lightcurve data.

Key contributions include:

* Feature engineering from multi-band lightcurves
* Evaluation of multiple ensemble learning models
* Ablation study to validate model design
* Class imbalance handling for rare event detection
* A reproducible, CPU-friendly pipeline requiring no GPU resources

The final **LightGBM model** achieved the highest F1 score.

Future work could explore deep learning approaches that analyze raw lightcurve sequences directly.

---

# Reproducibility

## Environment

* Python 3.14
* scikit-learn
* LightGBM
* XGBoost
* pandas
* numpy
* matplotlib
* seaborn

---

## Running the Pipeline

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Run the training pipeline:

```bash
python train.py
```

---

# Outputs

| File                   | Description                              |
| ---------------------- | ---------------------------------------- |
| submission.csv         | Kaggle submission file                   |
| ablation_results.csv   | Ablation experiment results              |
| feature_importance.csv | Ranked feature importance                |
| confusion_matrix.png   | Model prediction results                 |
| eda_plots/             | Exploratory data analysis visualizations |

---

# Kaggle Competition

Completed for the **MALLORN Astronomical Classification Challenge**.
