"""
Reusable ML utility functions for the RS Classification pipeline.

Extracted and simplified from the original modeling_pipeline.py.
No config.yaml dependency — all parameters are passed explicitly.
"""

import os
import warnings
from typing import Dict, Iterable, List, Tuple

from sklearn.exceptions import ConvergenceWarning

# Keep joblib single-threaded to avoid subprocess failures
os.environ.setdefault("JOBLIB_MULTIPROCESSING", "0")
os.environ.setdefault("JOBLIB_START_METHOD", "threading")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from joblib import parallel_backend
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
    auc,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
    cross_val_predict,
    train_test_split,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning, module="sklearn")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
N_JOBS = 1
RANDOM_STATE = 42

BASELINE_MODELS = {
    "Dummy": DummyClassifier(strategy="most_frequent", random_state=RANDOM_STATE),
    "RF": RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE
    ),
    "GB": GradientBoostingClassifier(n_estimators=100, random_state=RANDOM_STATE),
    "SVM": SVC(
        class_weight="balanced", probability=True, random_state=RANDOM_STATE
    ),
    "LogReg": LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
    ),
}

SMOTE_MODELS = {
    "RF_SMOTE": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
    "GB_SMOTE": GradientBoostingClassifier(n_estimators=100, random_state=RANDOM_STATE),
    "SVM_SMOTE": SVC(probability=True, random_state=RANDOM_STATE),
    "LogReg_SMOTE": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
}

TUNING_PARAM_GRIDS = {
    "RF": {
        "clf__n_estimators": [100, 200, 300],
        "clf__max_depth": [None, 10, 20, 30],
        "clf__min_samples_split": [2, 5, 10],
        "clf__min_samples_leaf": [1, 2, 4],
        "clf__max_features": ["sqrt", "log2"],
    },
    "GB": {
        "clf__n_estimators": [100, 150, 200],
        "clf__learning_rate": [0.01, 0.05, 0.1, 0.2],
        "clf__max_depth": [3, 4, 5],
        "clf__min_samples_split": [2, 5, 10],
        "clf__subsample": [0.8, 0.9, 1.0],
    },
    "SVM": {
        "clf__C": [0.1, 1, 10, 100],
        "clf__kernel": ["linear", "rbf", "poly"],
        "clf__gamma": ["scale", "auto", 0.1, 0.01],
        "clf__degree": [2, 3, 4],
    },
    "LogReg": {
        "clf__C": [0.1, 0.5, 1, 5, 10],
        "clf__penalty": ["l1", "l2"],
        "clf__solver": ["liblinear", "saga"],
        "clf__max_iter": [1000, 2000],
    },
}


# ============================================================================
# Feature Selection
# ============================================================================

def remove_highly_correlated_features(
    df: pd.DataFrame,
    feature_cols: List[str],
    correlation_threshold: float = 0.85,
) -> Tuple[List[str], pd.DataFrame, pd.DataFrame]:
    """
    Remove highly correlated features to reduce redundancy.

    Parameters
    ----------
    df : DataFrame with feature columns.
    feature_cols : Feature column names to analyze.
    correlation_threshold : Threshold above which features are removed.

    Returns
    -------
    (features_to_keep, correlation_matrix, removed_features_df)
    """
    print(f"\n  Correlation Analysis (threshold: {correlation_threshold})")
    print("-" * 60)

    X = df[feature_cols].copy().fillna(df[feature_cols].median())
    corr_matrix = X.corr().abs()

    removed_features = []
    removed_info = []
    features_to_keep = list(feature_cols)

    upper_tri = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )

    for col in upper_tri.columns:
        correlated = upper_tri.index[upper_tri[col] > correlation_threshold].tolist()
        for corr_feat in correlated:
            if corr_feat in features_to_keep and col in features_to_keep:
                features_to_keep.remove(corr_feat)
                removed_features.append(corr_feat)
                removed_info.append({
                    "removed_feature": corr_feat,
                    "correlated_with": col,
                    "correlation": corr_matrix.loc[corr_feat, col],
                })

    removed_df = pd.DataFrame(removed_info)

    print(f"  Original features: {len(feature_cols)}")
    print(f"  Removed (highly correlated): {len(removed_features)}")
    print(f"  Remaining features: {len(features_to_keep)}")

    if removed_features:
        print(f"\n  Removed features (corr > {correlation_threshold}):")
        for info in removed_info[:10]:
            print(
                f"    - {info['removed_feature']:<40} "
                f"(r={info['correlation']:.3f} with {info['correlated_with']})"
            )
        if len(removed_info) > 10:
            print(f"    ... and {len(removed_info) - 10} more")

    return features_to_keep, corr_matrix, removed_df


def select_top_features_by_importance(
    df: pd.DataFrame,
    targets: List[str],
    feature_cols: List[str] = None,
    n_features: int = 20,
    correlation_threshold: float = 0.85,
    random_state: int = RANDOM_STATE,
) -> Tuple[List[str], pd.DataFrame]:
    """
    Select top N features based on aggregated RF importance across targets.

    1. Removes highly correlated features.
    2. Trains RF per target to compute importance.
    3. Averages importance and selects top N.

    Parameters
    ----------
    df : Master dataset.
    targets : Target column names.
    feature_cols : Feature columns (auto-detected if None).
    n_features : Number of top features to select.
    correlation_threshold : Correlation filter threshold.
    random_state : Random seed.

    Returns
    -------
    (selected_feature_names, importance_dataframe)
    """
    print("\n" + "=" * 80)
    print(f"FEATURE SELECTION: Selecting Top {n_features} Features")
    print("=" * 80)

    if feature_cols is None:
        exclude_cols = {"ID", "Slope"} | set(targets)
        feature_cols = [
            col for col in df.columns
            if col not in exclude_cols
            and df[col].dtype in [np.float64, np.int64, float, int]
        ]

    print(f"  Total candidate features: {len(feature_cols)}")

    # Step 1: Remove highly correlated features
    if correlation_threshold < 1.0:
        feature_cols, corr_matrix, removed_df = remove_highly_correlated_features(
            df, feature_cols, correlation_threshold
        )

    # Step 2: Compute RF importance per target
    print(f"\n  Computing Feature Importance (Random Forest)")
    print("-" * 60)

    importance_results = {}
    for target in targets:
        if target not in df.columns:
            print(f"  Skipping {target}: not found in dataset")
            continue

        print(f"\n  Computing importance for: {target}")
        X = df[feature_cols].copy().fillna(df[feature_cols].median())
        y = df[target].copy()

        valid_mask = ~y.isna()
        X, y = X[valid_mask], y[valid_mask]

        if len(y) < 10:
            print(f"    Skipping {target}: insufficient samples ({len(y)})")
            continue

        rf = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=N_JOBS,
        )
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        rf.fit(X_scaled, y)

        importance_results[target] = dict(zip(feature_cols, rf.feature_importances_))
        print(f"    Computed importance for {len(feature_cols)} features")

    if not importance_results:
        print("  WARNING: No importance scores computed. Using all features.")
        return feature_cols[:n_features], pd.DataFrame()

    importance_df = pd.DataFrame(importance_results)
    importance_df.index.name = "feature"
    importance_df["mean_importance"] = importance_df.mean(axis=1)
    importance_df["max_importance"] = importance_df.max(axis=1)
    importance_df["min_importance"] = importance_df.min(axis=1)
    importance_df = importance_df.sort_values("mean_importance", ascending=False)

    top_features = importance_df.head(n_features).index.tolist()

    print(f"\n  Selected Top {n_features} Features:")
    print("-" * 60)
    for i, feat in enumerate(top_features, 1):
        mean_imp = importance_df.loc[feat, "mean_importance"]
        print(f"    {i:2d}. {feat:<45} (importance: {mean_imp:.4f})")

    return top_features, importance_df


# ============================================================================
# Baseline Modeling
# ============================================================================

def analyze_class_distributions(df: pd.DataFrame, tasks: Dict[str, List[str]]) -> None:
    """Print class distribution for each target."""
    print("\n" + "=" * 80)
    print("CLASS DISTRIBUTION ANALYSIS")
    print("=" * 80)
    for target in tasks:
        print(f"\n{target}:")
        counts = df[target].value_counts()
        pcts = df[target].value_counts(normalize=True) * 100
        for cls in counts.index:
            print(f"  Class {cls}: {counts[cls]} samples ({pcts[cls]:.2f}%)")


def get_best_models(
    results_df: pd.DataFrame, metric: str = "Test Bal Acc"
) -> pd.DataFrame:
    """Return best model per target by given metric."""
    best = results_df.loc[results_df.groupby("Target")[metric].idxmax()]
    print(f"\nBest models by {metric}:\n{best[['Target', 'Model', metric]]}")
    return best


def run_baseline_holdout(
    df: pd.DataFrame,
    tasks: Dict[str, List[str]],
    models: Dict[str, object] = None,
    test_size: float = 0.2,
) -> Tuple[pd.DataFrame, List[dict]]:
    """Train baseline models on a single 80-20 holdout split."""
    print("\n=== BASELINE 1: 80-20 SPLIT ===")
    models = models or BASELINE_MODELS
    results, all_reports = [], []

    for target, feats in tasks.items():
        print(f"\n{'=' * 60}\nTARGET: {target}\nFEATURES: {feats}\n{'=' * 60}")
        X, y = df[feats], df[target]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
        )

        for name, model in models.items():
            clf = Pipeline([("scaler", StandardScaler()), ("clf", clone(model))])
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            bal_acc = balanced_accuracy_score(y_test, y_pred)
            report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

            results.append({
                "Target": target,
                "Model": name,
                "Test Acc": acc,
                "Test Bal Acc": bal_acc,
                "Precision (macro avg)": report["macro avg"]["precision"],
                "Recall (macro avg)": report["macro avg"]["recall"],
                "F1 (macro avg)": report["macro avg"]["f1-score"],
                "Precision (weighted avg)": report["weighted avg"]["precision"],
                "Recall (weighted avg)": report["weighted avg"]["recall"],
                "F1 (weighted avg)": report["weighted avg"]["f1-score"],
            })

            all_reports.append({
                "Target": target,
                "Model": name,
                "Classification Report": report,
                "Predictions": y_pred,
                "True Labels": y_test,
                "Model Pipeline": clf,
            })

            print(f"\n--- {name} ---")
            print(f"Accuracy: {acc:.4f}")
            print(f"Balanced Accuracy: {bal_acc:.4f}")
            print(classification_report(y_test, y_pred, zero_division=0))

    return pd.DataFrame(results), all_reports


def run_baseline_cv(
    df: pd.DataFrame,
    tasks: Dict[str, List[str]],
    models: Dict[str, object] = None,
    n_splits: int = 5,
) -> pd.DataFrame:
    """Run 5-fold stratified cross-validation for baseline models."""
    print("\n=== BASELINE 2: 5-FOLD CROSS-VALIDATION ===")
    models = models or BASELINE_MODELS
    results = []
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    for target, feats in tasks.items():
        X, y = df[feats], df[target]
        for name, model in models.items():
            clf = Pipeline([("scaler", StandardScaler()), ("clf", clone(model))])
            with parallel_backend("threading", n_jobs=N_JOBS):
                scores = cross_validate(
                    clf, X, y, cv=cv, scoring="balanced_accuracy", n_jobs=N_JOBS
                )
            results.append({
                "Target": target,
                "Model": name,
                "Mean Bal Acc": scores["test_score"].mean(),
                "Std Dev": scores["test_score"].std(),
            })

    return pd.DataFrame(results)


def run_baseline_cv_concise(
    df: pd.DataFrame,
    tasks: Dict[str, List[str]],
    models: Dict[str, object] = None,
    n_splits: int = 5,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, dict]]]:
    """Cross-validation with aggregated classification reports."""
    print("\n=== BASELINE 2: 5-FOLD CROSS-VALIDATION (Concise) ===")
    models = models or BASELINE_MODELS
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    results = []
    classification_reports = {}

    for target, feats in tasks.items():
        X, y = df[feats], df[target]
        classification_reports[target] = {}

        for name, model in models.items():
            clf = Pipeline([("scaler", StandardScaler()), ("clf", clone(model))])
            with parallel_backend("threading", n_jobs=N_JOBS):
                y_pred = cross_val_predict(clf, X, y, cv=cv, n_jobs=N_JOBS)

            acc = accuracy_score(y, y_pred)
            bal_acc = balanced_accuracy_score(y, y_pred)
            report = classification_report(y, y_pred, output_dict=True, zero_division=0)

            results.append({
                "Target": target,
                "Model": name,
                "Mean Acc (CV)": acc,
                "Mean Bal Acc (CV)": bal_acc,
                "Precision (macro)": report["macro avg"]["precision"],
                "Recall (macro)": report["macro avg"]["recall"],
                "F1 (macro)": report["macro avg"]["f1-score"],
                "Precision (weighted)": report["weighted avg"]["precision"],
                "Recall (weighted)": report["weighted avg"]["recall"],
                "F1 (weighted)": report["weighted avg"]["f1-score"],
            })
            classification_reports[target][name] = report
            print(
                f"{target} - {name}: Bal Acc={bal_acc:.3f}, "
                f"Macro F1={report['macro avg']['f1-score']:.3f}"
            )

    return pd.DataFrame(results), classification_reports


# ============================================================================
# SMOTE
# ============================================================================

def apply_smote_enhanced(
    X: pd.DataFrame,
    y: pd.Series,
    k_neighbors: int = 5,
    random_state: int = RANDOM_STATE,
):
    """Custom SMOTE variant used inside CV loops."""
    np.random.seed(random_state)
    X_np = X.values if hasattr(X, "values") else np.array(X)
    y_np = y.values if hasattr(y, "values") else np.array(y)

    classes, counts = np.unique(y_np, return_counts=True)
    if len(classes) < 2:
        return X, y

    max_count = counts.max()
    minority_class = classes[np.argmin(counts)]
    n_synthetic = max(0, max_count - counts.min())
    if n_synthetic == 0:
        return X, y

    X_minority = X_np[y_np == minority_class]
    if len(X_minority) < 2:
        return X, y

    k = min(k_neighbors, len(X_minority) - 1)
    nbrs = NearestNeighbors(n_neighbors=k, algorithm="auto").fit(X_minority)
    _, indices = nbrs.kneighbors(X_minority)

    synthetic_samples = []
    for _ in range(n_synthetic):
        idx = np.random.randint(len(X_minority))
        neighbor_idx = np.random.choice(indices[idx])
        diff = X_minority[neighbor_idx] - X_minority[idx]
        synthetic_samples.append(X_minority[idx] + np.random.rand() * diff)

    X_combined = np.vstack([X_np, synthetic_samples])
    y_combined = np.hstack([y_np, [minority_class] * n_synthetic])

    if isinstance(X, pd.DataFrame):
        synthetic_df = pd.DataFrame(synthetic_samples, columns=X.columns)
        X_out = pd.concat([X, synthetic_df], ignore_index=True)
        y_out = pd.concat(
            [y, pd.Series([minority_class] * n_synthetic, name=y.name)],
            ignore_index=True,
        )
        return X_out, y_out

    return X_combined, y_combined


def run_smote_cv_comprehensive(
    df: pd.DataFrame,
    tasks: Dict[str, List[str]],
    models: Dict[str, object] = None,
    n_splits: int = 5,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run SMOTE + CV with per-fold detail for binary targets."""
    print("\n=== SMOTE: COMPREHENSIVE 5-FOLD CROSS-VALIDATION ===")
    models = models or SMOTE_MODELS
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    summary_results, per_fold_results = [], []

    for target, feats in tasks.items():
        n_classes = df[target].nunique()
        if n_classes > 2:
            print(f"\n{target}: skipping SMOTE (multiclass: {n_classes})")
            continue

        print(f"\n{'=' * 60}\nTarget: {target}\n{'=' * 60}")
        X, y = df[feats], df[target]
        counts = y.value_counts()
        print("  Original class distribution:")
        for cls, cnt in counts.items():
            print(f"    Class {cls}: {cnt} samples ({cnt / len(df) * 100:.1f}%)")

        for name, model in models.items():
            print(f"\n  Model: {name}")
            fold_metrics = {
                "accuracy": [], "balanced_accuracy": [],
                "f1_macro": [], "f1_weighted": [],
            }

            for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X, y), 1):
                X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
                y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

                X_res, y_res = apply_smote_enhanced(X_train, y_train)
                clf = Pipeline([("scaler", StandardScaler()), ("clf", clone(model))])
                clf.fit(X_res, y_res)
                y_pred = clf.predict(X_test)

                acc = accuracy_score(y_test, y_pred)
                bal_acc = balanced_accuracy_score(y_test, y_pred)
                report = classification_report(
                    y_test, y_pred, output_dict=True, zero_division=0
                )

                fold_metrics["accuracy"].append(acc)
                fold_metrics["balanced_accuracy"].append(bal_acc)
                fold_metrics["f1_macro"].append(report["macro avg"]["f1-score"])
                fold_metrics["f1_weighted"].append(report["weighted avg"]["f1-score"])

                per_fold_results.append({
                    "Target": target,
                    "Model": name,
                    "Fold": fold_idx,
                    "Accuracy": acc,
                    "Balanced_Accuracy": bal_acc,
                    "F1_Macro": report["macro avg"]["f1-score"],
                    "F1_Weighted": report["weighted avg"]["f1-score"],
                    "Report": report,
                })

            mean_bal = np.mean(fold_metrics["balanced_accuracy"])
            std_bal = np.std(fold_metrics["balanced_accuracy"])
            mean_f1 = np.mean(fold_metrics["f1_macro"])
            std_f1 = np.std(fold_metrics["f1_macro"])

            summary_results.append({
                "Target": target,
                "Model": name,
                "Mean_Accuracy": np.mean(fold_metrics["accuracy"]),
                "Accuracy_Std": np.std(fold_metrics["accuracy"]),
                "Mean_Balanced_Accuracy": mean_bal,
                "Balanced_Accuracy_Std": std_bal,
                "Mean_F1_Macro": mean_f1,
                "F1_Macro_Std": std_f1,
                "CV_Score_Range": f"{mean_bal:.3f} +/- {std_bal:.3f}",
            })

            print(
                f"    Fold results (Balanced Accuracy): "
                f"{[f'{x:.3f}' for x in fold_metrics['balanced_accuracy']]}"
            )
            print(f"    Mean +/- Std: {mean_bal:.3f} +/- {std_bal:.3f}")
            print(f"    Mean F1 Macro: {mean_f1:.3f} +/- {std_f1:.3f}")

    return pd.DataFrame(summary_results), pd.DataFrame(per_fold_results)


def compare_smote_vs_baseline(
    baseline_df: pd.DataFrame, smote_df: pd.DataFrame
) -> pd.DataFrame:
    """Compare SMOTE vs baseline balanced accuracy."""
    print("\n" + "=" * 80)
    print("SMOTE VS BASELINE COMPARISON")
    print("=" * 80)

    bl = baseline_df.rename(columns={"Mean Bal Acc": "Mean_Balanced_Accuracy"}).copy()
    bl["Model_Type"] = "Baseline"

    sm = smote_df.copy()
    sm["Model_Type"] = "SMOTE"
    # Strip _SMOTE suffix so model names align for comparison
    sm["Model"] = sm["Model"].str.replace("_SMOTE", "", regex=False)

    combined = pd.concat([bl, sm], ignore_index=True)
    pivot = combined.pivot_table(
        index=["Target", "Model"],
        columns="Model_Type",
        values="Mean_Balanced_Accuracy",
        aggfunc="first",
    )
    pivot["Improvement"] = pivot.get("SMOTE", 0) - pivot.get("Baseline", 0)
    print(pivot)
    return pivot


def pick_best_per_target(
    baseline_cv: pd.DataFrame,
    smote_summary: pd.DataFrame,
    targets: List[str],
    top_n: int = 2,
) -> Dict[str, dict]:
    """
    Data-driven selection of the best model+strategy per target.

    Pools baseline CV and SMOTE CV results, ranks by Mean Balanced Accuracy,
    and returns the top N candidates per target — regardless of whether they
    used SMOTE or not.

    Parameters
    ----------
    baseline_cv : DataFrame from run_baseline_cv() with columns
        [Target, Model, Mean Bal Acc, Std Dev].
    smote_summary : DataFrame from run_smote_cv_comprehensive() with columns
        [Target, Model, Mean_Balanced_Accuracy, ...].
    targets : List of target names.
    top_n : Number of top candidates per target to return for tuning.

    Returns
    -------
    Dict[str, dict] keyed by target, each containing:
        - "best_model": str  (e.g. "SVM")
        - "best_score": float
        - "use_smote": bool
        - "alternative": str
        - "alt_score": float
        - "alt_use_smote": bool
        - "all_ranked": DataFrame of all candidates ranked
    """
    print("\n" + "=" * 80)
    print("DATA-DRIVEN MODEL SELECTION (Baseline vs SMOTE)")
    print("=" * 80)

    # Normalize baseline CV into a common schema
    bl = baseline_cv[baseline_cv["Target"].isin(targets)].copy()
    bl = bl.rename(columns={"Mean Bal Acc": "Score", "Std Dev": "Std"})
    bl["Strategy"] = "Baseline"
    bl["Use_SMOTE"] = False
    bl["Base_Model"] = bl["Model"]

    # Normalize SMOTE summary into the same schema
    sm = smote_summary[smote_summary["Target"].isin(targets)].copy()
    sm = sm.rename(columns={
        "Mean_Balanced_Accuracy": "Score",
        "Balanced_Accuracy_Std": "Std",
    })
    sm["Strategy"] = "SMOTE"
    sm["Use_SMOTE"] = True
    sm["Base_Model"] = sm["Model"].str.replace("_SMOTE", "", regex=False)

    combined = pd.concat(
        [bl[["Target", "Base_Model", "Score", "Std", "Strategy", "Use_SMOTE"]],
         sm[["Target", "Base_Model", "Score", "Std", "Strategy", "Use_SMOTE"]]],
        ignore_index=True,
    )

    # Exclude Dummy classifier
    combined = combined[combined["Base_Model"] != "Dummy"]

    picks = {}
    for target in targets:
        t_data = combined[combined["Target"] == target].sort_values(
            "Score", ascending=False
        ).reset_index(drop=True)

        print(f"\n  {target} — All candidates ranked:")
        print(f"  {'Rank':<5} {'Model':<12} {'Strategy':<10} {'Score':<8} {'Std':<8}")
        print(f"  {'-'*43}")
        for i, row in t_data.iterrows():
            marker = " <-- BEST" if i == 0 else (" <-- ALT" if i == 1 else "")
            print(
                f"  {i+1:<5} {row['Base_Model']:<12} {row['Strategy']:<10} "
                f"{row['Score']:.4f}  {row['Std']:.4f}{marker}"
            )

        best = t_data.iloc[0]
        alt = t_data.iloc[1] if len(t_data) > 1 else best

        picks[target] = {
            "best_model": best["Base_Model"],
            "best_score": best["Score"],
            "use_smote": bool(best["Use_SMOTE"]),
            "alternative": alt["Base_Model"],
            "alt_score": alt["Score"],
            "alt_use_smote": bool(alt["Use_SMOTE"]),
            "all_ranked": t_data,
        }

        smote_tag = "+ SMOTE" if best["Use_SMOTE"] else "(no SMOTE)"
        alt_tag = "+ SMOTE" if alt["Use_SMOTE"] else "(no SMOTE)"
        print(f"\n  >>> Best: {best['Base_Model']} {smote_tag} = {best['Score']:.4f}")
        print(f"  >>> Alt:  {alt['Base_Model']} {alt_tag} = {alt['Score']:.4f}")

    return picks


# ============================================================================
# Hyperparameter Tuning
# ============================================================================

def tune_hyperparameters(
    df: pd.DataFrame,
    tasks: Dict[str, List[str]],
    model_picks: Dict[str, dict] = None,
    param_grids: dict = None,
    n_iter: int = 15,
) -> Tuple[Dict[str, dict], Dict[str, object]]:
    """
    Randomized hyperparameter search for top candidate models.

    Each candidate is tuned with or without SMOTE based on what
    ``pick_best_per_target()`` determined — NOT hard-coded.

    Parameters
    ----------
    df : Master dataset.
    tasks : {target: [features]} dict.
    model_picks : Output of ``pick_best_per_target()``.  Each entry has:
        best_model, use_smote, alternative, alt_use_smote.
        If None, a default (SVM+SMOTE / LogReg no-SMOTE) is used.
    param_grids : Parameter grids per model type.
    n_iter : Number of random search iterations.

    Returns
    -------
    (tuning_results, best_estimators)
    """
    print("\n" + "=" * 80)
    print("HYPERPARAMETER TUNING FOR BEST MODELS")
    print("=" * 80)

    param_grids = param_grids or TUNING_PARAM_GRIDS
    models = BASELINE_MODELS

    if model_picks is None:
        model_picks = {
            "y_LandDegradation": {
                "best_model": "SVM", "use_smote": True,
                "alternative": "LogReg", "alt_use_smote": False,
            },
            "y_CroppingSystem": {
                "best_model": "SVM", "use_smote": True,
                "alternative": "RF", "alt_use_smote": False,
            },
        }

    # Filter to only targets in tasks
    picks = {k: v for k, v in model_picks.items() if k in tasks}

    tuning_results, best_estimators = {}, {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    for target, pick in picks.items():
        print(f"\n{'=' * 60}\nTUNING: {target}\n{'=' * 60}")
        feats = tasks[target]
        X, y = df[feats], df[target]

        # Build a list of (model_name, use_smote) candidates to tune
        candidates = [
            (pick["best_model"], pick["use_smote"]),
            (pick["alternative"], pick.get("alt_use_smote", False)),
        ]

        for model_name, use_smote in candidates:
            smote_label = "+ SMOTE" if use_smote else "(no SMOTE)"
            print(f"\n  Tuning: {model_name} {smote_label}")

            if use_smote:
                pipeline = ImbPipeline([
                    ("scaler", StandardScaler()),
                    ("smote", SMOTE(random_state=RANDOM_STATE)),
                    ("clf", models[model_name]),
                ])
                model_type = f"{model_name}_SMOTE"
            else:
                pipeline = ImbPipeline([
                    ("scaler", StandardScaler()),
                    ("clf", models[model_name]),
                ])
                model_type = model_name

            param_grid = dict(param_grids.get(model_name, {}))

            search = RandomizedSearchCV(
                pipeline,
                param_grid,
                n_iter=n_iter,
                cv=cv,
                scoring="balanced_accuracy",
                n_jobs=N_JOBS,
                verbose=1,
                random_state=RANDOM_STATE,
            )

            with parallel_backend("threading", n_jobs=N_JOBS):
                search.fit(X, y)

            key = f"{target}_{model_type}"
            tuning_results[key] = {
                "best_score": search.best_score_,
                "best_params": search.best_params_,
                "best_estimator": search.best_estimator_,
                "use_smote": use_smote,
            }
            best_estimators[key] = search.best_estimator_

            print(f"    Best CV Score: {search.best_score_:.4f}")
            print("    Best Parameters:")
            for param, value in search.best_params_.items():
                print(f"      {param}: {value}")

            # Holdout evaluation
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
            )
            best_model = search.best_estimator_
            best_model.fit(X_tr, y_tr)
            y_pred = best_model.predict(X_te)
            test_bal_acc = balanced_accuracy_score(y_te, y_pred)
            test_f1 = f1_score(y_te, y_pred, average="macro")
            tuning_results[key]["test_bal_acc"] = test_bal_acc
            tuning_results[key]["test_f1_macro"] = test_f1
            print(f"    Test Balanced Accuracy: {test_bal_acc:.4f}")
            print(f"    Test Macro F1: {test_f1:.4f}")

    return tuning_results, best_estimators


# ============================================================================
# Ensemble Models
# ============================================================================

def create_ensemble_models(
    df: pd.DataFrame,
    tasks: Dict[str, List[str]],
    best_estimators: Dict[str, object],
) -> Dict[str, dict]:
    """Create Voting and Stacking ensembles from tuned models."""
    print("\n" + "=" * 80)
    print("ENSEMBLE MODEL CREATION")
    print("=" * 80)
    ensemble_results = {}

    for target, feats in tasks.items():
        print(f"\n{'=' * 60}\nENSEMBLE FOR: {target}\n{'=' * 60}")
        X, y = df[feats], df[target]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
        )

        est_list = [
            (key, est) for key, est in best_estimators.items()
            if key.startswith(target)
        ]
        if len(est_list) < 2:
            print("  Not enough models for ensemble")
            continue

        final_est = LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        )
        ensembles = {
            "Voting": VotingClassifier(
                estimators=est_list, voting="soft", n_jobs=N_JOBS
            ),
            "Stacking": StackingClassifier(
                estimators=est_list, final_estimator=final_est,
                cv=5, n_jobs=N_JOBS,
            ),
        }

        for ens_name, ens_clf in ensembles.items():
            print(f"\n  Training {ens_name}...")
            ens_pipeline = Pipeline([
                ("scaler", StandardScaler()),
                ("ensemble", ens_clf),
            ])
            ens_pipeline.fit(X_train, y_train)
            y_pred = ens_pipeline.predict(X_test)

            acc = accuracy_score(y_test, y_pred)
            bal_acc = balanced_accuracy_score(y_test, y_pred)
            f1_m = f1_score(y_test, y_pred, average="macro")

            ensemble_results[f"{target}_{ens_name}"] = {
                "accuracy": acc,
                "balanced_accuracy": bal_acc,
                "f1_macro": f1_m,
                "model": ens_pipeline,
            }
            print(
                f"    Accuracy: {acc:.4f}, "
                f"Balanced Accuracy: {bal_acc:.4f}, "
                f"Macro F1: {f1_m:.4f}"
            )

    return ensemble_results


# ============================================================================
# Final Model Selection
# ============================================================================

def select_final_models(
    df: pd.DataFrame,
    tasks: Dict[str, List[str]],
    recommendations: Dict[str, dict] = None,
    best_estimators: Dict[str, object] = None,
) -> Dict[str, dict]:
    """
    Train and evaluate final models, returning fitted pipelines.

    The ``recommendations`` dict is typically built from
    ``pick_best_per_target()`` output, so the SMOTE decision is
    data-driven rather than hardcoded.

    Parameters
    ----------
    df : Master dataset.
    tasks : {target: [features]}.
    recommendations : {target: {"recommended_model", "use_smote", "reason", ...}}.
        If None, defaults to SVM without SMOTE for both targets.
    best_estimators : {key: fitted_pipeline} from ``tune_hyperparameters()``.
        Keys follow the pattern ``{target}_{ModelName}`` or
        ``{target}_{ModelName}_SMOTE``.  When provided, the tuned
        pipeline is cloned and used instead of building a fresh model
        with hardcoded default hyperparameters.
    """
    print("\n" + "=" * 80)
    print("FINAL MODEL SELECTION SUMMARY")
    print("=" * 80)

    default_recommendations = {
        "y_LandDegradation": {
            "recommended_model": "SVM",
            "reason": "Default",
            "use_smote": False,
            "target_type": "Binary",
        },
        "y_CroppingSystem": {
            "recommended_model": "SVM",
            "reason": "Default",
            "use_smote": False,
            "target_type": "Binary",
        },
    }
    recommendations = recommendations or default_recommendations
    final_selection = {}

    for target in tasks.keys():
        rec = recommendations.get(target, {
            "recommended_model": "RF",
            "reason": "Default",
            "use_smote": False,
            "target_type": "Binary",
        })

        use_smote = rec.get("use_smote", False)
        model_name = rec["recommended_model"]
        smote_tag = "+ SMOTE" if use_smote else "(no SMOTE)"

        print(f"\n{target}:")
        print(f"  Model: {model_name} {smote_tag}")
        print(f"  Reason: {rec.get('reason', 'N/A')}")

        feats = tasks[target]
        X, y = df[feats], df[target]

        # --- Try to reuse the tuned estimator from tune_hyperparameters() ---
        pipeline = None
        if best_estimators is not None:
            smote_suffix = "_SMOTE" if use_smote else ""
            est_key = f"{target}_{model_name}{smote_suffix}"
            tuned_est = best_estimators.get(est_key)
            if tuned_est is not None:
                pipeline = clone(tuned_est)
                print(f"  Using tuned estimator: {est_key}")

        # Fallback: build from hardcoded defaults (backwards compatibility)
        if pipeline is None:
            if model_name == "RF":
                base = RandomForestClassifier(
                    n_estimators=200, max_depth=None, min_samples_split=5,
                    min_samples_leaf=2, max_features="sqrt",
                    class_weight="balanced", random_state=RANDOM_STATE,
                )
            elif model_name == "SVM":
                base = SVC(
                    C=10, kernel="rbf", gamma="scale",
                    class_weight="balanced", probability=True,
                    random_state=RANDOM_STATE,
                )
            elif model_name == "GB":
                base = GradientBoostingClassifier(
                    n_estimators=100, random_state=RANDOM_STATE,
                )
            else:  # LogReg
                base = LogisticRegression(
                    C=1, penalty="l2", class_weight="balanced",
                    max_iter=1000, random_state=RANDOM_STATE,
                )

            if use_smote:
                pipeline = ImbPipeline([
                    ("scaler", StandardScaler()),
                    ("smote", SMOTE(random_state=RANDOM_STATE)),
                    ("clf", base),
                ])
            else:
                pipeline = ImbPipeline([
                    ("scaler", StandardScaler()),
                    ("clf", base),
                ])
            print(f"  Using default estimator (no tuned version found)")

        # 5-fold CV
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        cv_scores = []
        for train_idx, test_idx in cv.split(X, y):
            fold_pipe = clone(pipeline)
            fold_pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
            y_pred = fold_pipe.predict(X.iloc[test_idx])
            cv_scores.append(balanced_accuracy_score(y.iloc[test_idx], y_pred))

        cv_scores = np.array(cv_scores)
        print(f"  CV Balanced Accuracy: {cv_scores.mean():.3f} +/- {cv_scores.std():.3f}")

        # Holdout evaluation
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
        )
        pipeline.fit(X_tr, y_tr)
        y_pred = pipeline.predict(X_te)
        test_bal_acc = balanced_accuracy_score(y_te, y_pred)
        test_f1 = f1_score(y_te, y_pred, average="macro")
        print(f"  Test Balanced Accuracy: {test_bal_acc:.3f}")
        print(f"  Test Macro F1: {test_f1:.3f}")

        # Fit on full data for export
        pipeline.fit(X, y)

        final_selection[target] = {
            "model": pipeline,
            "features": feats,
            "cv_score_mean": cv_scores.mean(),
            "cv_score_std": cv_scores.std(),
            "test_bal_acc": test_bal_acc,
            "test_f1_macro": test_f1,
            "recommendation": rec,
        }

    return final_selection


# ============================================================================
# Feature Importance
# ============================================================================

def _extract_classifier(model):
    """Return the core classifier step from a pipeline."""
    if hasattr(model, "named_steps"):
        if "clf" in model.named_steps:
            return model.named_steps["clf"]
        if "ensemble" in model.named_steps:
            return model.named_steps["ensemble"]
    return None


def compute_feature_importance(
    model_info: dict,
    df: pd.DataFrame,
    target: str,
    out_dir: str = "feature_importance",
    top_n: int = 15,
    n_repeats: int = 10,
) -> dict:
    """Compute feature importance for a fitted pipeline."""
    os.makedirs(out_dir, exist_ok=True)
    model = model_info["model"]
    features = list(model_info["features"])
    classifier = _extract_classifier(model)
    model_type = type(classifier).__name__

    importances, std, method = None, None, ""

    if hasattr(classifier, "feature_importances_"):
        importances = classifier.feature_importances_
        std = np.zeros_like(importances)
        method = "Feature Importance"
    elif hasattr(classifier, "coef_"):
        coefs = classifier.coef_
        importances = np.abs(coefs).mean(axis=0) if coefs.ndim > 1 else np.abs(coefs)
        std = np.zeros_like(importances)
        method = "Coefficient Magnitude"
    else:
        X, y = df[features], df[target]
        print(f"  Computing permutation importance for {target} ({model_type})...")
        perm = permutation_importance(
            model, X, y,
            n_repeats=n_repeats, random_state=RANDOM_STATE,
            n_jobs=N_JOBS, scoring="f1_macro",
        )
        importances = perm.importances_mean
        std = perm.importances_std
        method = "Permutation Importance"

    importance_df = pd.DataFrame({
        "feature": features,
        "importance": importances,
        "std": std,
        "importance_abs": np.abs(importances),
    }).sort_values("importance_abs", ascending=False)

    csv_file = f"{out_dir}/{target}_importance.csv"
    importance_df.to_csv(csv_file, index=False)

    top_df = importance_df.head(min(top_n, len(features)))
    fig, ax = plt.subplots(figsize=(12, 8))
    y_pos = np.arange(len(top_df))
    if np.any(std > 0):
        ax.barh(y_pos, top_df["importance"], xerr=top_df["std"],
                color="skyblue", ecolor="black", capsize=5)
    else:
        ax.barh(y_pos, top_df["importance"], color="skyblue")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_df["feature"])
    ax.set_xlabel(f"Feature Importance ({method})")
    ax.set_title(f"Feature Importance - {target} ({model_type})", fontsize=16, pad=20)
    ax.invert_yaxis()
    fig.tight_layout()

    plot_file = f"{out_dir}/{target}_importance.png"
    fig.savefig(plot_file, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"  {target}: saved {csv_file} and {plot_file}")
    return {
        "importance_df": importance_df,
        "plot_file": plot_file,
        "csv_file": csv_file,
        "method": method,
        "model_type": model_type,
    }


def run_feature_importance(
    final_models: Dict[str, dict],
    df: pd.DataFrame,
    out_dir: str = "feature_importance",
    top_n: int = 15,
) -> Tuple[Dict[str, dict], pd.DataFrame]:
    """Run feature importance for all final models."""
    print("\n" + "=" * 80)
    print("FEATURE IMPORTANCE EXTRACTION")
    print("=" * 80)

    all_importance = {}
    for target, model_info in final_models.items():
        print(f"\n{'=' * 60}\nFeature Importance for: {target}\n{'=' * 60}")
        all_importance[target] = compute_feature_importance(
            model_info, df, target=target, out_dir=out_dir, top_n=top_n
        )

    all_features: set = set()
    for result in all_importance.values():
        all_features.update(result["importance_df"]["feature"].tolist())

    feature_usage = pd.DataFrame(index=list(all_features))
    for target, result in all_importance.items():
        feature_usage[target] = (
            result["importance_df"].set_index("feature")["importance_abs"]
        )
    feature_usage = feature_usage.fillna(0)
    feature_usage["mean_importance"] = feature_usage.mean(axis=1)
    feature_usage["max_importance"] = feature_usage.max(axis=1)
    feature_usage["used_in_models"] = (feature_usage.iloc[:, :-2] > 0).sum(axis=1)

    usage_file = f"{out_dir}/feature_usage_matrix.csv"
    feature_usage.to_csv(usage_file)
    print(f"\n  Feature usage matrix saved: {usage_file}")
    return all_importance, feature_usage


# ============================================================================
# Evaluation & Visualization
# ============================================================================

def compute_confidence_intervals(
    df: pd.DataFrame,
    tasks: Dict[str, List[str]],
    final_models: Dict[str, dict],
    n_bootstrap: int = 1000,
    ci: float = 0.95,
) -> pd.DataFrame:
    """Bootstrap confidence intervals for balanced accuracy.

    IMPORTANT: The model stored in ``final_models`` is fitted on the
    **full** dataset (for export).  To get honest evaluation metrics we
    must **clone + re-fit** on the training split only, then predict on
    the held-out test split.
    """
    print("\n" + "=" * 80)
    print("CONFIDENCE INTERVALS (Bootstrap)")
    print("=" * 80)

    rng = np.random.RandomState(RANDOM_STATE)
    results = []

    for target, model_info in final_models.items():
        feats = model_info["features"]
        model = model_info["model"]
        X, y = df[feats], df[target]
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
        )

        # Re-fit on train split only to avoid data leakage
        eval_model = clone(model)
        eval_model.fit(X_tr, y_tr)
        y_pred = eval_model.predict(X_te)
        point_est = balanced_accuracy_score(y_te, y_pred)

        boot_scores = []
        n_test = len(y_te)
        for _ in range(n_bootstrap):
            idx = rng.randint(0, n_test, size=n_test)
            boot_scores.append(balanced_accuracy_score(y_te.iloc[idx], y_pred[idx]))

        alpha = (1 - ci) / 2
        lower = np.percentile(boot_scores, 100 * alpha)
        upper = np.percentile(boot_scores, 100 * (1 - alpha))

        results.append({
            "Target": target,
            "Balanced_Accuracy": round(point_est, 4),
            "CI_Lower": round(lower, 4),
            "CI_Upper": round(upper, 4),
        })
        print(f"  {target}: {point_est:.4f} [{lower:.4f}, {upper:.4f}]")

    return pd.DataFrame(results)


def save_confusion_matrices(
    df: pd.DataFrame,
    tasks: Dict[str, List[str]],
    final_models: Dict[str, dict],
    out_dir: str = "artifacts",
) -> None:
    """Save confusion matrix CSVs and heatmap PNGs."""
    os.makedirs(out_dir, exist_ok=True)
    print("\n" + "=" * 80)
    print("CONFUSION MATRICES")
    print("=" * 80)

    for target, model_info in final_models.items():
        feats = model_info["features"]
        model = model_info["model"]
        X, y = df[feats], df[target]
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
        )
        # Re-fit on train split only to avoid data leakage
        eval_model = clone(model)
        eval_model.fit(X_tr, y_tr)
        y_pred = eval_model.predict(X_te)
        labels = sorted(y.unique())
        cm = confusion_matrix(y_te, y_pred, labels=labels)
        cm_df = pd.DataFrame(cm, index=labels, columns=labels)
        cm_df.to_csv(f"{out_dir}/{target}_confusion_matrix.csv")

        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        ax.figure.colorbar(im, ax=ax)
        ax.set(
            xticks=np.arange(len(labels)),
            yticks=np.arange(len(labels)),
            xticklabels=labels, yticklabels=labels,
            ylabel="True label", xlabel="Predicted label",
            title=f"Confusion Matrix - {target}",
        )
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(
                    j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                )
        fig.tight_layout()
        fig.savefig(
            f"{out_dir}/{target}_confusion_matrix.png", dpi=150, bbox_inches="tight"
        )
        plt.close(fig)
        print(f"  {target}: saved to {out_dir}/{target}_confusion_matrix.{{csv,png}}")


def save_roc_curves(
    df: pd.DataFrame,
    tasks: Dict[str, List[str]],
    final_models: Dict[str, dict],
    out_dir: str = "artifacts",
) -> None:
    """Save ROC curves for binary targets."""
    os.makedirs(out_dir, exist_ok=True)
    print("\n" + "=" * 80)
    print("ROC CURVES (binary targets)")
    print("=" * 80)

    for target, model_info in final_models.items():
        if df[target].nunique() > 2:
            print(f"  {target}: skipped (multiclass)")
            continue

        feats = model_info["features"]
        model = model_info["model"]
        X, y = df[feats], df[target]
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
        )

        # Re-fit on train split only to avoid data leakage
        eval_model = clone(model)
        eval_model.fit(X_tr, y_tr)

        if hasattr(eval_model, "predict_proba"):
            y_score = eval_model.predict_proba(X_te)[:, 1]
        elif hasattr(eval_model, "decision_function"):
            y_score = eval_model.decision_function(X_te)
        else:
            print(f"  {target}: skipped (no probability output)")
            continue

        fpr, tpr, _ = roc_curve(y_te, y_score)
        roc_auc = auc(fpr, tpr)

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc:.3f}")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set(
            xlabel="False Positive Rate",
            ylabel="True Positive Rate",
            title=f"ROC Curve - {target}",
        )
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(
            f"{out_dir}/{target}_roc_curve.png", dpi=150, bbox_inches="tight"
        )
        plt.close(fig)
        print(f"  {target}: AUC={roc_auc:.3f}, saved to {out_dir}/{target}_roc_curve.png")


# ============================================================================
# Phase 2+3: Extended CV (Baseline + SMOTE) — Pre-Split Data
# ============================================================================

def run_cv_extended(
    X: pd.DataFrame,
    y: pd.Series,
    pipeline,
    n_splits: int = 5,
    label: str = "",
) -> dict:
    """
    Run stratified K-fold CV with expanded metrics on pre-split training data.

    Returns dict with mean/std for: balanced_accuracy, f1_macro,
    precision_macro, recall_macro.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    metrics = {
        "balanced_accuracy": [], "f1_macro": [],
        "precision_macro": [], "recall_macro": [],
    }

    for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X, y)):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

        pipe = clone(pipeline)
        pipe.fit(X_tr, y_tr)
        y_pred = pipe.predict(X_val)

        metrics["balanced_accuracy"].append(balanced_accuracy_score(y_val, y_pred))
        metrics["f1_macro"].append(f1_score(y_val, y_pred, average="macro"))
        metrics["precision_macro"].append(precision_score(y_val, y_pred, average="macro", zero_division=0))
        metrics["recall_macro"].append(recall_score(y_val, y_pred, average="macro", zero_division=0))

    result = {}
    for key, values in metrics.items():
        arr = np.array(values)
        result[f"{key}_mean"] = arr.mean()
        result[f"{key}_std"] = arr.std()
        result[f"{key}_values"] = values
    result["label"] = label
    return result


def run_baseline_cv_extended(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    target_name: str,
    models: dict = None,
    n_splits: int = 5,
) -> pd.DataFrame:
    """
    Phase 2: Baseline CV with class_weight='balanced' on pre-split training data.
    Returns DataFrame with expanded metrics per model.
    """
    models = models or BASELINE_MODELS
    print(f"\n{'=' * 60}")
    print(f"BASELINE CV: {target_name}")
    print(f"{'=' * 60}")

    rows = []
    for model_name, model in models.items():
        pipeline = ImbPipeline([
            ("scaler", StandardScaler()),
            ("clf", clone(model)),
        ])
        result = run_cv_extended(X_train, y_train, pipeline, n_splits, label=model_name)

        print(f"  {model_name:10s}: BalAcc={result['balanced_accuracy_mean']:.3f}±{result['balanced_accuracy_std']:.3f}  "
              f"F1={result['f1_macro_mean']:.3f}±{result['f1_macro_std']:.3f}  "
              f"Prec={result['precision_macro_mean']:.3f}  Rec={result['recall_macro_mean']:.3f}")

        rows.append({
            "Target": target_name, "Model": model_name, "Strategy": "Baseline",
            "BalAcc_Mean": result["balanced_accuracy_mean"],
            "BalAcc_Std": result["balanced_accuracy_std"],
            "F1_Macro_Mean": result["f1_macro_mean"],
            "F1_Macro_Std": result["f1_macro_std"],
            "Precision_Mean": result["precision_macro_mean"],
            "Recall_Mean": result["recall_macro_mean"],
        })

    return pd.DataFrame(rows)


def run_smote_cv_extended(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    target_name: str,
    models: dict = None,
    n_splits: int = 5,
) -> pd.DataFrame:
    """
    Phase 3: SMOTE CV (no class_weight) on pre-split training data.
    Returns DataFrame with expanded metrics per model.
    """
    models = models or SMOTE_MODELS
    print(f"\n{'=' * 60}")
    print(f"SMOTE CV: {target_name}")
    print(f"{'=' * 60}")

    rows = []
    for model_name, model in models.items():
        pipeline = ImbPipeline([
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("clf", clone(model)),
        ])
        result = run_cv_extended(X_train, y_train, pipeline, n_splits, label=model_name)

        print(f"  {model_name:15s}: BalAcc={result['balanced_accuracy_mean']:.3f}±{result['balanced_accuracy_std']:.3f}  "
              f"F1={result['f1_macro_mean']:.3f}±{result['f1_macro_std']:.3f}  "
              f"Prec={result['precision_macro_mean']:.3f}  Rec={result['recall_macro_mean']:.3f}")

        rows.append({
            "Target": target_name, "Model": model_name, "Strategy": "SMOTE",
            "BalAcc_Mean": result["balanced_accuracy_mean"],
            "BalAcc_Std": result["balanced_accuracy_std"],
            "F1_Macro_Mean": result["f1_macro_mean"],
            "F1_Macro_Std": result["f1_macro_std"],
            "Precision_Mean": result["precision_macro_mean"],
            "Recall_Mean": result["recall_macro_mean"],
        })

    return pd.DataFrame(rows)


# ============================================================================
# Phase 4: Hyperparameter Tuning — Pre-Split Data
# ============================================================================

def tune_on_train(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    target_name: str,
    model_picks: dict,
    param_grids: dict = None,
    n_iter: int = 15,
) -> Tuple[dict, dict]:
    """
    Phase 4: Hyperparameter tuning on training data only (no internal holdout).

    Parameters
    ----------
    X_train, y_train : Training data only.
    target_name : Target column name.
    model_picks : {best_model, use_smote, alternative, alt_use_smote, ...}
    param_grids : Optional custom param grids.
    n_iter : Number of random search iterations.

    Returns
    -------
    (tuning_results, best_estimators) — same format as tune_hyperparameters()
    """
    param_grids = param_grids or TUNING_PARAM_GRIDS
    models = BASELINE_MODELS

    print(f"\n{'=' * 60}")
    print(f"TUNING: {target_name}")
    print(f"{'=' * 60}")

    candidates = [
        (model_picks["best_model"], model_picks["use_smote"]),
        (model_picks["alternative"], model_picks.get("alt_use_smote", False)),
    ]

    tuning_results, best_estimators = {}, {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    for model_name, use_smote in candidates:
        smote_label = "+ SMOTE" if use_smote else "(no SMOTE)"
        print(f"\n  Tuning: {model_name} {smote_label}")

        if use_smote:
            pipeline = ImbPipeline([
                ("scaler", StandardScaler()),
                ("smote", SMOTE(random_state=RANDOM_STATE)),
                ("clf", models[model_name]),
            ])
            model_type = f"{model_name}_SMOTE"
        else:
            pipeline = ImbPipeline([
                ("scaler", StandardScaler()),
                ("clf", models[model_name]),
            ])
            model_type = model_name

        param_grid = dict(param_grids.get(model_name, {}))

        search = RandomizedSearchCV(
            pipeline, param_grid, n_iter=n_iter, cv=cv,
            scoring="balanced_accuracy", n_jobs=N_JOBS,
            verbose=1, random_state=RANDOM_STATE,
        )

        with parallel_backend("threading", n_jobs=N_JOBS):
            search.fit(X_train, y_train)

        key = f"{target_name}_{model_type}"
        tuning_results[key] = {
            "best_score": search.best_score_,
            "best_params": search.best_params_,
            "best_estimator": search.best_estimator_,
            "use_smote": use_smote,
        }
        best_estimators[key] = search.best_estimator_

        print(f"    Best CV Balanced Accuracy: {search.best_score_:.4f}")
        print("    Best Parameters:")
        for param, value in search.best_params_.items():
            print(f"      {param}: {value}")

    return tuning_results, best_estimators


# ============================================================================
# Phase 5: Threshold Optimization
# ============================================================================

def optimize_threshold(
    model,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    target_name: str,
    n_splits: int = 5,
    out_dir: str = "artifacts",
) -> dict:
    """
    Phase 5: Find optimal classification threshold using cross_val_predict
    on training data and Precision-Recall curve analysis.

    Returns dict with optimal_threshold, pr_auc, and pr_curve data.
    """
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n{'=' * 60}")
    print(f"THRESHOLD OPTIMIZATION: {target_name}")
    print(f"{'=' * 60}")

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    # Get cross-validated probability predictions on training set
    y_proba = cross_val_predict(
        clone(model), X_train, y_train, cv=cv, method="predict_proba"
    )[:, 1]

    # Compute PR curve (for visualisation and PR-AUC reporting)
    precisions, recalls, thresholds = precision_recall_curve(y_train, y_proba)
    pr_auc_val = average_precision_score(y_train, y_proba)

    # Find threshold that maximises F1 Macro on CV predictions.
    # F1 macro = average of per-class F1 scores, which penalises both poor
    # precision and poor recall for either class.  Balanced-accuracy only
    # considers per-class recall, so it can pick thresholds that push
    # predictions toward the minority class, destroying precision and F1.
    f1m_scores = []
    for thr in thresholds:
        y_pred_thr = (y_proba >= thr).astype(int)
        f1m_scores.append(f1_score(y_train, y_pred_thr, average="macro", zero_division=0))
    best_idx = int(np.argmax(f1m_scores))
    optimal_threshold = float(thresholds[best_idx]) if best_idx < len(thresholds) else 0.5

    # Metrics at optimal threshold
    y_pred_opt = (y_proba >= optimal_threshold).astype(int)
    ba_at_thr = balanced_accuracy_score(y_train, y_pred_opt)
    f1m_at_thr = f1_score(y_train, y_pred_opt, average="macro", zero_division=0)
    prec_at = precision_score(y_train, y_pred_opt, zero_division=0)
    rec_at = recall_score(y_train, y_pred_opt, zero_division=0)

    print(f"  PR-AUC: {pr_auc_val:.4f}")
    print(f"  Optimal threshold (max F1 Macro on CV): {optimal_threshold:.4f}")
    print(f"  At threshold: F1m={f1m_at_thr:.3f}, BalAcc={ba_at_thr:.3f}, Precision={prec_at:.3f}, Recall={rec_at:.3f}")

    # Plot PR curve
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(recalls, precisions, lw=2, label=f"PR-AUC = {pr_auc_val:.3f}")
    ax.axvline(x=rec_at, color="red", linestyle="--", alpha=0.5,
               label=f"Optimal threshold = {optimal_threshold:.3f}")
    ax.scatter([rec_at], [prec_at], color="red", s=100, zorder=5)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curve — {target_name}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{out_dir}/{target_name}_pr_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_dir}/{target_name}_pr_curve.png")

    return {
        "optimal_threshold": float(optimal_threshold),
        "pr_auc": float(pr_auc_val),
        "best_f1_macro": float(f1m_at_thr),
        "best_balanced_accuracy": float(ba_at_thr),
        "best_precision": float(prec_at),
        "best_recall": float(rec_at),
    }


# ============================================================================
# Phase 6: Final Test Evaluation
# ============================================================================

def evaluate_on_test(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    target_name: str,
    threshold: float = 0.5,
) -> dict:
    """
    Phase 6: Evaluate fitted model ONCE on held-out test set.

    Parameters
    ----------
    model : Fitted pipeline.
    X_test, y_test : Held-out test data.
    target_name : For labeling.
    threshold : Classification threshold (from Phase 5).

    Returns dict with all evaluation metrics.
    """
    print(f"\n{'=' * 60}")
    print(f"FINAL TEST EVALUATION: {target_name}")
    print(f"{'=' * 60}")
    print(f"  Threshold: {threshold:.4f}")

    # Get predictions + probabilities.
    # At threshold=0.5, use model.predict() — this honours the native decision
    # boundary (class_weight, SMOTE scaling) and avoids SVM Platt-scaling
    # miscalibration with imbalanced data.
    if threshold == 0.5:
        y_pred = model.predict(X_test)
        y_proba = (model.predict_proba(X_test)[:, 1]
                   if hasattr(model, "predict_proba") else None)
    elif hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= threshold).astype(int)
    else:
        y_pred = model.predict(X_test)
        y_proba = None

    f1_m = f1_score(y_test, y_pred, average="macro")
    prec_m = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec_m = recall_score(y_test, y_pred, average="macro", zero_division=0)
    bal_acc = balanced_accuracy_score(y_test, y_pred)

    result = {
        "target": target_name,
        "threshold": threshold,
        "balanced_accuracy": bal_acc,
        "f1_macro": f1_m,
        "precision_macro": prec_m,
        "recall_macro": rec_m,
    }

    # ROC-AUC
    if y_proba is not None:
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        result["roc_auc"] = auc(fpr, tpr)
    else:
        result["roc_auc"] = np.nan

    print(f"  Balanced Accuracy: {bal_acc:.4f}")
    print(f"  F1 Macro:          {f1_m:.4f}")
    print(f"  Precision Macro:   {prec_m:.4f}")
    print(f"  Recall Macro:      {rec_m:.4f}")
    print(f"  ROC-AUC:           {result['roc_auc']:.4f}")

    # Classification report
    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred))

    return result


def compute_ci_on_test(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    target_name: str,
    threshold: float = 0.5,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
) -> dict:
    """Bootstrap confidence intervals on test predictions."""
    rng = np.random.RandomState(RANDOM_STATE)

    # Use model.predict() at threshold=0.5 (see evaluate_on_test docstring).
    if threshold == 0.5:
        y_pred = model.predict(X_test)
    elif hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= threshold).astype(int)
    else:
        y_pred = model.predict(X_test)

    point_est = balanced_accuracy_score(y_test, y_pred)

    boot_scores = []
    n_test = len(y_test)
    y_test_arr = np.array(y_test)
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n_test, size=n_test)
        boot_scores.append(balanced_accuracy_score(y_test_arr[idx], y_pred[idx]))

    alpha = (1 - ci) / 2
    lower = np.percentile(boot_scores, 100 * alpha)
    upper = np.percentile(boot_scores, 100 * (1 - alpha))

    print(f"  {target_name}: BalAcc={point_est:.4f} [{lower:.4f}, {upper:.4f}]")

    return {
        "Target": target_name,
        "Balanced_Accuracy": round(point_est, 4),
        "CI_Lower": round(lower, 4),
        "CI_Upper": round(upper, 4),
    }


def save_test_confusion_matrix(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    target_name: str,
    threshold: float = 0.5,
    out_dir: str = "artifacts",
) -> None:
    """Save confusion matrix from test predictions."""
    os.makedirs(out_dir, exist_ok=True)

    # Use model.predict() at threshold=0.5 (see evaluate_on_test docstring).
    if threshold == 0.5:
        y_pred = model.predict(X_test)
    elif hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= threshold).astype(int)
    else:
        y_pred = model.predict(X_test)

    labels = sorted(y_test.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    cm_df.to_csv(f"{out_dir}/{target_name}_confusion_matrix.csv")

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(len(labels)), yticks=np.arange(len(labels)),
           xticklabels=labels, yticklabels=labels,
           ylabel="True label", xlabel="Predicted label",
           title=f"Confusion Matrix — {target_name}")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/{target_name}_confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  {target_name}: saved to {out_dir}/{target_name}_confusion_matrix.{{csv,png}}")


def save_test_roc_curve(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    target_name: str,
    threshold: float = 0.5,
    out_dir: str = "artifacts",
) -> None:
    """Save ROC curve from test predictions."""
    os.makedirs(out_dir, exist_ok=True)

    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        y_score = model.decision_function(X_test)
    else:
        print(f"  {target_name}: skipped (no probability output)")
        return

    fpr, tpr, _ = roc_curve(y_test, y_score)
    roc_auc_val = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc_val:.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate",
           title=f"ROC Curve — {target_name}")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/{target_name}_roc_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  {target_name}: AUC={roc_auc_val:.3f}, saved to {out_dir}/{target_name}_roc_curve.png")
