"""
Rosales, Kean Louis R.
Ranigo, Gerome
Cipriaso, James

MALLORN Astronomical Classification Challenge
Tidal Disruption Event Binary Classification
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, classification_report, confusion_matrix
import xgboost as xgb
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import json
import warnings

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────
DATA_DIR    = Path(".")
DATASET_DIR = DATA_DIR / "dataset"
OUTPUT_DIR  = Path("outputs")
SEED        = 42
N_FOLDS     = 5
FILTERS     = ["u", "g", "r", "i", "z", "y"]


# ── Data Loading ──────────────────────────────────────────────────────

def load_all_data():
    """Load log files and lightcurves from all 20 splits."""
    print("Loading log files ...")
    train_log = pd.read_csv(DATA_DIR / "train_log.csv")
    test_log  = pd.read_csv(DATA_DIR / "test_log.csv")
    print(f"  Train: {len(train_log)} objects  |  Test: {len(test_log)} objects")

    print("Loading lightcurves from 20 splits ...")
    train_parts, test_parts = [], []
    for i in range(1, 21):
        d = DATASET_DIR / f"split_{i:02d}"
        train_parts.append(pd.read_csv(d / "train_full_lightcurves.csv"))
        test_parts.append(pd.read_csv(d / "test_full_lightcurves.csv"))
        print(f"  split_{i:02d} loaded")

    train_lc = pd.concat(train_parts, ignore_index=True)
    test_lc  = pd.concat(test_parts,  ignore_index=True)
    del train_parts, test_parts

    print(f"  Train LC rows: {len(train_lc):,}  |  Test LC rows: {len(test_lc):,}")
    return train_log, test_log, train_lc, test_lc


# ── Exploratory Data Analysis ─────────────────────────────────────────

def perform_eda(train_log, train_lc):
    """Generate and save EDA plots."""
    print("\n=== Exploratory Data Analysis ===")
    eda_dir = OUTPUT_DIR / "eda"
    eda_dir.mkdir(parents=True, exist_ok=True)

    tde   = train_log["target"].sum()
    total = len(train_log)
    print(f"  TDE: {tde} ({tde/total*100:.1f}%)  |  Non-TDE: {total-tde}")

    spec_counts = train_log["SpecType"].value_counts()
    print(f"  SpecTypes: {dict(spec_counts)}")

    # 1 – class distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    train_log["target"].value_counts().sort_index().plot.bar(
        ax=axes[0], color=["steelblue", "tomato"])
    axes[0].set_title("Binary Target Distribution")
    axes[0].set_xticklabels(["Non-TDE (0)", "TDE (1)"], rotation=0)
    axes[0].set_ylabel("Count")

    spec_counts.plot.bar(ax=axes[1])
    axes[1].set_title("Spectral Type Distribution")
    axes[1].set_ylabel("Count")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(eda_dir / "class_distribution.png", dpi=150)
    plt.close()

    # 2 – redshift & extinction
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for t, lbl in [(0, "Non-TDE"), (1, "TDE")]:
        s = train_log[train_log["target"] == t]
        axes[0].hist(s["Z"], bins=50, alpha=0.6, label=lbl)
        axes[1].hist(s["EBV"], bins=50, alpha=0.6, label=lbl)
    axes[0].set_xlabel("Redshift (Z)");  axes[0].set_title("Redshift by Class");  axes[0].legend()
    axes[1].set_xlabel("E(B-V)");        axes[1].set_title("Extinction by Class"); axes[1].legend()
    plt.tight_layout()
    plt.savefig(eda_dir / "redshift_ebv.png", dpi=150)
    plt.close()

    # 3 – example lightcurves (3 TDE + 3 non-TDE)
    tde_ids     = train_log[train_log["target"] == 1]["object_id"].values[:3]
    non_tde_ids = train_log[train_log["target"] == 0]["object_id"].values[:3]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    for col, oid in enumerate(tde_ids):
        obj = train_lc[train_lc["object_id"] == oid]
        for filt in FILTERS:
            fd = obj[obj["Filter"] == filt].sort_values("Time (MJD)")
            if len(fd):
                axes[0][col].errorbar(fd["Time (MJD)"], fd["Flux"],
                                      yerr=fd["Flux_err"], fmt=".", label=filt, alpha=.7, markersize=3)
        axes[0][col].set_title(f"TDE: {oid[:25]}…")
        axes[0][col].set_xlabel("Time (MJD)"); axes[0][col].set_ylabel("Flux (μJy)")
        axes[0][col].legend(fontsize=6)

    for col, oid in enumerate(non_tde_ids):
        obj = train_lc[train_lc["object_id"] == oid]
        for filt in FILTERS:
            fd = obj[obj["Filter"] == filt].sort_values("Time (MJD)")
            if len(fd):
                axes[1][col].errorbar(fd["Time (MJD)"], fd["Flux"],
                                      yerr=fd["Flux_err"], fmt=".", label=filt, alpha=.7, markersize=3)
        axes[1][col].set_title(f"Non-TDE: {oid[:25]}…")
        axes[1][col].set_xlabel("Time (MJD)"); axes[1][col].set_ylabel("Flux (μJy)")
        axes[1][col].legend(fontsize=6)

    plt.tight_layout()
    plt.savefig(eda_dir / "example_lightcurves.png", dpi=150)
    plt.close()

    # 4 – observations per filter
    fig, ax = plt.subplots(figsize=(8, 5))
    train_lc["Filter"].value_counts().sort_index().plot.bar(ax=ax, color="steelblue")
    ax.set_title("Observations per Filter"); ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig(eda_dir / "filter_counts.png", dpi=150)
    plt.close()

    # 5 – correlation of log features
    fig, ax = plt.subplots(figsize=(6, 5))
    corr_cols = ["Z", "EBV", "target"]
    sns.heatmap(train_log[corr_cols].corr(), annot=True, cmap="coolwarm", ax=ax)
    ax.set_title("Log Feature Correlations")
    plt.tight_layout()
    plt.savefig(eda_dir / "correlation_heatmap.png", dpi=150)
    plt.close()

    print(f"  Plots saved to {eda_dir}/")


# ── Feature Engineering ───────────────────────────────────────────────

def _per_filter_features(group):
    """Features for one (object_id, Filter) group."""
    flux     = group["Flux"].values
    flux_err = group["Flux_err"].values
    time     = group["Time (MJD)"].values

    idx = np.argsort(time)
    flux, flux_err, time = flux[idx], flux_err[idx], time[idx]
    n = len(flux)

    safe_err = np.maximum(flux_err, 1e-10)
    weights  = 1.0 / (safe_err ** 2)

    mean_f = np.mean(flux)
    std_f  = float(np.std(flux)) if n > 1 else 0.0
    min_f  = np.min(flux)
    max_f  = np.max(flux)

    f = {
        "n_obs":         n,
        "mean_flux":     mean_f,
        "std_flux":      std_f,
        "median_flux":   np.median(flux),
        "min_flux":      min_f,
        "max_flux":      max_f,
        "amplitude":     max_f - min_f,
        "mean_flux_err": np.mean(flux_err),
        "mean_snr":      float(np.mean(flux / safe_err)),
        "max_snr":       float(np.max(flux / safe_err)),
        "weighted_mean": float(np.sum(flux * weights) / np.sum(weights)),
        "frac_positive": float(np.mean(flux > 0)),
    }

    # higher-order statistics
    _skew = float(stats.skew(flux)) if n >= 3 else 0.0
    _kurt = float(stats.kurtosis(flux)) if n >= 3 else 0.0
    f["skew"]     = _skew if np.isfinite(_skew) else 0.0
    f["kurtosis"] = _kurt if np.isfinite(_kurt) else 0.0

    # percentiles
    f["flux_p10"] = float(np.percentile(flux, 10))
    f["flux_p90"] = float(np.percentile(flux, 90))
    f["iqr"]      = float(np.percentile(flux, 75) - np.percentile(flux, 25))

    # beyond 1-sigma
    f["beyond_1std"] = float(np.mean(np.abs(flux - mean_f) > std_f)) if std_f > 0 else 0.0

    # time-domain
    span = time[-1] - time[0] if n > 1 else 1.0
    f["time_span"]         = span
    f["time_to_peak_frac"] = (time[np.argmax(flux)] - time[0]) / max(span, 1.0)

    # slopes
    if n > 1:
        dt    = np.maximum(np.diff(time), 1e-10)
        dflux = np.diff(flux)
        slopes = dflux / dt
        f["max_slope"]  = float(np.max(np.abs(slopes)))
        f["mean_slope"] = float(np.mean(slopes))
        f["std_slope"]  = float(np.std(slopes))
        pos = slopes[slopes > 0]
        neg = slopes[slopes < 0]
        f["max_rise_slope"]    = float(np.max(pos)) if len(pos) else 0.0
        f["max_decline_slope"] = float(np.min(neg)) if len(neg) else 0.0
    else:
        f["max_slope"] = f["mean_slope"] = f["std_slope"] = 0.0
        f["max_rise_slope"] = f["max_decline_slope"] = 0.0

    f["flux_ratio"] = min_f / max_f if max_f != 0 else 0.0

    return pd.Series(f)


def _global_features(group):
    """Cross-filter aggregate features for one object."""
    return pd.Series({
        "total_n_obs":      len(group),
        "n_filters":        group["Filter"].nunique(),
        "total_time_span":  group["Time (MJD)"].max() - group["Time (MJD)"].min(),
        "global_mean_flux": group["Flux"].mean(),
        "global_std_flux":  group["Flux"].std(),
        "global_max_flux":  group["Flux"].max(),
        "global_amplitude": group["Flux"].max() - group["Flux"].min(),
    })


def extract_features(log_df, lc_df):
    """Build the full feature matrix for one split (train or test)."""
    # per-filter features
    print("  Per-filter features ...")
    pf = (
        lc_df
        .groupby(["object_id", "Filter"])
        .apply(_per_filter_features, include_groups=False)
    )

    # pivot → wide format (columns = feature_filter)
    pivoted = pf.unstack("Filter")
    pivoted.columns = [f"{feat}_{filt}" for feat, filt in pivoted.columns]

    # ensure every expected filter column exists
    feat_names = list(pf.columns)
    for feat in feat_names:
        for filt in FILTERS:
            col = f"{feat}_{filt}"
            if col not in pivoted.columns:
                pivoted[col] = np.nan
    pivoted = pivoted.reset_index()

    # global features
    print("  Global features ...")
    gf = (
        lc_df
        .groupby("object_id")
        .apply(_global_features, include_groups=False)
        .reset_index()
    )

    # colour indices (flux difference between adjacent bands)
    print("  Colour features ...")
    mf = lc_df.groupby(["object_id", "Filter"])["Flux"].mean().unstack(fill_value=np.nan)
    colours = pd.DataFrame(index=mf.index)
    for f1, f2 in [("u","g"),("g","r"),("r","i"),("i","z"),("z","y")]:
        if f1 in mf.columns and f2 in mf.columns:
            colours[f"color_{f1}_{f2}"] = mf[f1] - mf[f2]
    colours = colours.reset_index()

    # log features
    log_cols_keep = ["object_id", "Z", "EBV"]
    if "Z_err" in log_df.columns:
        log_cols_keep.append("Z_err")
    log_feats = log_df[log_cols_keep].copy()

    # merge everything
    features = pivoted
    features = features.merge(gf,        on="object_id", how="outer")
    features = features.merge(colours,   on="object_id", how="outer")
    features = features.merge(log_feats, on="object_id", how="left")

    print(f"  -> {features.shape[1]-1} features for {len(features)} objects")
    return features


# ── Model Helpers ─────────────────────────────────────────────────────

def optimize_threshold(y_true, y_proba):
    """Grid-search the classification threshold that maximises F1."""
    best_f1, best_t = 0.0, 0.5
    for t in np.arange(0.05, 0.95, 0.01):
        f1 = f1_score(y_true, (y_proba >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t


def evaluate_cv(X, y, model_fn, n_folds=N_FOLDS):
    """Stratified k-fold CV returning (mean_f1, std_f1)."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    scores = []
    for train_idx, val_idx in skf.split(X, y):
        model = model_fn()
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        proba = model.predict_proba(X.iloc[val_idx])[:, 1]
        t = optimize_threshold(y.iloc[val_idx], proba)
        scores.append(f1_score(y.iloc[val_idx], (proba >= t).astype(int), zero_division=0))
    return float(np.mean(scores)), float(np.std(scores))


# ── Ablation Study ────────────────────────────────────────────────────

def run_ablation(X, y, log_cols, lc_cols):
    """Compare models and feature subsets via stratified CV."""
    print("\n=== Ablation Study ===")
    scale = float((y == 0).sum()) / max(int((y == 1).sum()), 1)
    results = []

    configs = [
        ("RF  - log only",
            log_cols,
            lambda: RandomForestClassifier(
                n_estimators=200, random_state=SEED, class_weight="balanced")),
        ("RF  - LC only",
            lc_cols,
            lambda: RandomForestClassifier(
                n_estimators=200, random_state=SEED, class_weight="balanced")),
        ("RF  - all features",
            None,
            lambda: RandomForestClassifier(
                n_estimators=200, random_state=SEED, class_weight="balanced")),
        ("XGB - all features",
            None,
            lambda: xgb.XGBClassifier(
                n_estimators=300, max_depth=6, learning_rate=0.1,
                scale_pos_weight=scale, random_state=SEED, eval_metric="logloss")),
        ("LGBM - all features",
            None,
            lambda: lgb.LGBMClassifier(
                n_estimators=300, max_depth=6, learning_rate=0.1,
                scale_pos_weight=scale, random_state=SEED, verbose=-1)),
        ("LGBM - no balancing",
            None,
            lambda: lgb.LGBMClassifier(
                n_estimators=300, max_depth=6, learning_rate=0.1,
                random_state=SEED, verbose=-1)),
        ("LGBM - tuned",
            None,
            lambda: lgb.LGBMClassifier(
                n_estimators=500, max_depth=8, learning_rate=0.05,
                num_leaves=63, min_child_samples=20,
                scale_pos_weight=scale, subsample=0.8, colsample_bytree=0.8,
                reg_alpha=0.1, reg_lambda=0.1,
                random_state=SEED, verbose=-1)),
    ]

    for i, (name, cols, fn) in enumerate(configs, 1):
        Xi = X[cols].fillna(0) if cols is not None else X.fillna(0)
        mean_f1, std_f1 = evaluate_cv(Xi, y, fn)
        results.append((name, mean_f1, std_f1))
        print(f"  [{i}/{len(configs)}] {name:<28s}  F1 = {mean_f1:.4f} +/- {std_f1:.4f}")

    # summary table
    print("\n" + "=" * 62)
    print(f"  {'Experiment':<28s}  {'Mean F1':>8s}  {'+/- Std':>8s}")
    print("-" * 62)
    for name, m, s in results:
        print(f"  {name:<28s}  {m:>8.4f}  {s:>8.4f}")
    print("=" * 62)

    # save
    pd.DataFrame(results, columns=["Experiment", "Mean_F1", "Std_F1"]).to_csv(
        OUTPUT_DIR / "ablation_results.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    names = [r[0] for r in results]
    means = [r[1] for r in results]
    stds  = [r[2] for r in results]
    y_pos = range(len(names))
    ax.barh(y_pos, means, xerr=stds, color="steelblue", edgecolor="black")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names)
    ax.set_xlabel("F1 Score")
    ax.set_title("Ablation Study - 5-Fold Stratified CV")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "ablation_results.png", dpi=150)
    plt.close()

    return results


# ── Final Model ───────────────────────────────────────────────────────

def train_final_model(X, y):
    """Train the best model (tuned LightGBM), find optimal threshold."""
    print("\n=== Training Final Model (LightGBM - tuned) ===")
    scale = float((y == 0).sum()) / max(int((y == 1).sum()), 1)

    model = lgb.LGBMClassifier(
        n_estimators=500, max_depth=8, learning_rate=0.05,
        num_leaves=63, min_child_samples=20,
        scale_pos_weight=scale, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.1, reg_lambda=0.1,
        random_state=SEED, verbose=-1,
    )

    # cross-validation to find optimal threshold
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    thresholds, f1s = [], []
    all_val_true, all_val_proba = [], []

    for fold, (ti, vi) in enumerate(skf.split(X, y), 1):
        model.fit(X.iloc[ti], y.iloc[ti])
        proba = model.predict_proba(X.iloc[vi])[:, 1]
        t = optimize_threshold(y.iloc[vi], proba)
        f1 = f1_score(y.iloc[vi], (proba >= t).astype(int), zero_division=0)
        thresholds.append(t)
        f1s.append(f1)
        all_val_true.extend(y.iloc[vi].values)
        all_val_proba.extend(proba)
        print(f"  Fold {fold}: F1 = {f1:.4f}  threshold = {t:.2f}")

    opt_t = float(np.mean(thresholds))
    print(f"\n  Mean CV F1  = {np.mean(f1s):.4f} +/- {np.std(f1s):.4f}")
    print(f"  Opt. thresh = {opt_t:.3f}")

    # classification report on aggregated OOF predictions
    all_val_true  = np.array(all_val_true)
    all_val_proba = np.array(all_val_proba)
    all_val_pred  = (all_val_proba >= opt_t).astype(int)
    print(f"\n  OOF Classification Report:")
    print(classification_report(all_val_true, all_val_pred,
                                target_names=["Non-TDE", "TDE"]))

    # confusion matrix plot
    cm = confusion_matrix(all_val_true, all_val_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Non-TDE", "TDE"],
                yticklabels=["Non-TDE", "TDE"], ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix (OOF)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    # retrain on ALL training data
    model.fit(X, y)

    # feature importance
    imp = pd.DataFrame({
        "feature": X.columns,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)
    imp.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)

    top = imp.head(30)
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.barh(range(len(top)), top["importance"].values, color="steelblue")
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top["feature"].values)
    ax.invert_yaxis()
    ax.set_xlabel("Importance (split count)")
    ax.set_title("Top 30 Features")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_importance.png", dpi=150)
    plt.close()

    print(f"\n  Top 10 features:")
    for _, row in imp.head(10).iterrows():
        print(f"    {row['feature']:<40s}  {int(row['importance'])}")

    return model, opt_t


# ── Submission ────────────────────────────────────────────────────────

def generate_submission(model, threshold, X_test, test_ids):
    """Predict on test set and write submission.csv."""
    print("\n=== Generating Submission ===")
    proba = model.predict_proba(X_test)[:, 1]
    preds = (proba >= threshold).astype(int)

    sub = pd.DataFrame({"object_id": test_ids, "prediction": preds})

    # match sample_submission order
    sample = pd.read_csv(DATA_DIR / "sample_submission.csv")
    sub = sub.set_index("object_id").loc[sample["object_id"]].reset_index()

    sub.to_csv("submission.csv", index=False)

    n_tde = int(preds.sum())
    print(f"  {n_tde} TDE  /  {len(preds)-n_tde} Non-TDE  ({n_tde/len(preds)*100:.1f}% TDE)")
    print("  -> submission.csv written")


# ── Main ──────────────────────────────────────────────────────────────

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)

    # 1 – Load data
    train_log, test_log, train_lc, test_lc = load_all_data()

    # 2 – EDA
    perform_eda(train_log, train_lc)

    # 3 – Feature extraction
    print("\nExtracting TRAIN features ...")
    train_feat = extract_features(train_log, train_lc)
    print("Extracting TEST features ...")
    test_feat  = extract_features(test_log, test_lc)

    # align target
    target_map = train_log.set_index("object_id")["target"]
    y = train_feat["object_id"].map(target_map).astype(int)

    # feature columns (exclude object_id)
    feat_cols = sorted([c for c in train_feat.columns if c != "object_id"])

    # align train / test columns
    for c in feat_cols:
        if c not in test_feat.columns:
            test_feat[c] = 0.0
    for c in test_feat.columns:
        if c not in feat_cols and c != "object_id":
            feat_cols.append(c)
            train_feat[c] = 0.0

    feat_cols = sorted(feat_cols)
    X_train = train_feat[feat_cols].fillna(0).astype(float)
    X_test  = test_feat[feat_cols].fillna(0).astype(float)

    log_cols = [c for c in feat_cols if c in ("Z", "Z_err", "EBV")]
    lc_cols  = [c for c in feat_cols if c not in log_cols]

    print(f"\nFeature matrix: {X_train.shape[0]} train x {X_train.shape[1]} features")

    # 4 – Ablation study
    ablation = run_ablation(X_train, y, log_cols, lc_cols)

    # 5 – Final model
    model, threshold = train_final_model(X_train, y)

    # 6 – Submission
    generate_submission(model, threshold, X_test, test_feat["object_id"])

    # 7 – Summary
    summary = {
        "train_objects": int(X_train.shape[0]),
        "test_objects":  int(X_test.shape[0]),
        "n_features":    int(X_train.shape[1]),
        "threshold":     float(threshold),
        "ablation": [
            {"name": n, "f1": round(f, 4), "std": round(s, 4)}
            for n, f, s in ablation
        ],
    }
    with open(OUTPUT_DIR / "summary.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("\n=== All done! ===")
    print(f"  Outputs   : {OUTPUT_DIR}/")
    print(f"  Submission: submission.csv")


if __name__ == "__main__":
    main()
