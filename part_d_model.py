
from pathlib import Path
import json

import numpy as np
import pandas as pd

from imblearn.over_sampling import SMOTE

from sklearn.base import clone
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    cross_val_predict,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

INPUT_FILE = Path("outputs/subscriber_features.csv")
OUTPUT_DIR = Path("outputs")

RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5

NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
]

CATEGORICAL_FEATURES = [
    "line",
    "contract",
]

LEAKAGE_FEATURES = [
    "retention_offer_declined",
    "cancellation_reason",
]

TARGET = "churned"

THRESHOLDS = np.round(np.arange(0.10, 0.701, 0.05), 2)

CONTACT_COST_INR = 500
CONTACT_COST_DOUBLED_INR = 1000
RETENTION_RATE = 0.35
RETAINED_SUBSCRIBER_VALUE_INR = 4800


# ------------------------------------------------------------
# General helpers
# ------------------------------------------------------------

def write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)


def make_pipeline(model):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", clone(model)),
    ])


def sample_std(values):
    return float(np.std(values, ddof=1))


def get_coefficient_summary(pipeline):
    coefficients = np.sort(
        np.abs(pipeline.named_steps["model"].coef_.ravel())
    )

    largest = float(coefficients[-1])

    if len(coefficients) <= 1:
        median_other = 0.0
    else:
        median_other = float(np.median(coefficients[:-1]))

    return largest, median_other


def validate_input(df):
    required = (
        ["subscriber_id"]
        + NUMERIC_FEATURES
        + CATEGORICAL_FEATURES
        + LEAKAGE_FEATURES
        + [TARGET]
    )

    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(
            "subscriber_features.csv is missing columns: "
            + ", ".join(missing)
        )

    if len(df) != 2388:
        raise ValueError(
            f"Expected 2388 subscribers, found {len(df)}"
        )

    if df["subscriber_id"].duplicated().any():
        raise ValueError("subscriber_id contains duplicate values")

    if not df["subscriber_id"].is_monotonic_increasing:
        raise ValueError(
            "subscriber_features.csv must already be ordered "
            "by subscriber_id. Do not sort it in this script."
        )

    if df[TARGET].isna().any():
        raise ValueError("The churned target contains missing values")

    if not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError("The churned target must contain only 0 and 1")


# ------------------------------------------------------------
# Load and prepare data
# ------------------------------------------------------------

def load_data():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"{INPUT_FILE} not found. Run Part B first."
        )

    df = pd.read_csv(INPUT_FILE)
    validate_input(df)

    # Convert numeric columns explicitly.
    for column in NUMERIC_FEATURES:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # An empty ticket count means that the subscriber had no such tickets.
    df["tickets_90d"] = df["tickets_90d"].fillna(0)
    df["high_priority_tickets"] = (
        df["high_priority_tickets"].fillna(0)
    )

    y = df[TARGET].astype(int)

    # Encoding is deliberately performed before the split.
    X = pd.get_dummies(
        df[NUMERIC_FEATURES + CATEGORICAL_FEATURES],
        columns=CATEGORICAL_FEATURES,
        drop_first=True,
    ).astype(float)

    if X.shape[1] != 12:
        raise ValueError(
            f"Expected 12 encoded features, found {X.shape[1]}: "
            f"{X.columns.tolist()}"
        )

    return df, X, y


# ------------------------------------------------------------
# 1. Split and baseline
# ------------------------------------------------------------

def split_data(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    return X_train, X_test, y_train, y_test


def write_split_and_baseline(
    y_train,
    y_test,
    smote_train_rows,
    smote_train_churners,
):
    lazy_predictions = np.zeros(len(y_test), dtype=int)

    result = {
        "train_rows": int(len(y_train)),
        "test_rows": int(len(y_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": float(
            accuracy_score(y_test, lazy_predictions)
        ),
        "lazy_recall": float(
            recall_score(
                y_test,
                lazy_predictions,
                zero_division=0,
            )
        ),
        "smote_train_rows": int(smote_train_rows),
        "smote_train_churners": int(smote_train_churners),
    }

    write_json(
        OUTPUT_DIR / "split_and_baseline.json",
        result,
    )


# ------------------------------------------------------------
# 2. Leakage scan and leakage model comparison
# ------------------------------------------------------------

def write_leakage_scan(df):
    scan_df = df[NUMERIC_FEATURES].copy()

    # For this diagnostic scan only, avg_resolution_hours is
    # filled using its median across the complete dataset.
    scan_df["avg_resolution_hours"] = (
        scan_df["avg_resolution_hours"].fillna(
            scan_df["avg_resolution_hours"].median()
        )
    )

    # The two leakage candidates are represented as numeric
    # indicators. cancellation_reason is non-empty or empty.
    scan_df["retention_offer_declined"] = pd.to_numeric(
        df["retention_offer_declined"],
        errors="coerce",
    )

    scan_df["cancellation_reason"] = (
        df["cancellation_reason"]
        .fillna("")
        .astype(str)
        .str.strip()
        .ne("")
        .astype(int)
    )

    rows = []

    for feature in NUMERIC_FEATURES + LEAKAGE_FEATURES:
        values = scan_df[feature].astype(float)

        if values.isna().any():
            raise ValueError(
                f"Missing values remain in leakage scan feature {feature}"
            )

        auc = roc_auc_score(df[TARGET], values)
        direction_free_auc = max(auc, 1.0 - auc)

        rows.append({
            "feature": feature,
            "single_feature_auc": float(direction_free_auc),
            "flagged": bool(direction_free_auc >= 0.90),
        })

    pd.DataFrame(rows).to_csv(
        OUTPUT_DIR / "leakage_scan.csv",
        index=False,
    )


def write_leakage_model_comparison(
    df,
    X,
    X_train,
    X_test,
    y_train,
    y_test,
):
    leak_data = pd.DataFrame(index=df.index)

    leak_data["retention_offer_declined"] = pd.to_numeric(
        df["retention_offer_declined"],
        errors="coerce",
    )

    leak_data["cancellation_reason"] = (
        df["cancellation_reason"]
        .fillna("")
        .astype(str)
        .str.strip()
        .ne("")
        .astype(int)
    )

    X_with_leaks = pd.concat(
        [X, leak_data],
        axis=1,
    )

    X_with_leaks_train = X_with_leaks.loc[X_train.index]
    X_with_leaks_test = X_with_leaks.loc[X_test.index]

    variants = [
        ("clean", X_train, X_test),
        (
            "with_leaks",
            X_with_leaks_train,
            X_with_leaks_test,
        ),
    ]

    rows = []

    for variant, train_features, test_features in variants:
        pipeline = make_pipeline(
            LogisticRegression(
                max_iter=1000,
                random_state=RANDOM_STATE,
            )
        )

        pipeline.fit(train_features, y_train)

        probabilities = pipeline.predict_proba(
            test_features
        )[:, 1]

        test_auc = roc_auc_score(
            y_test,
            probabilities,
        )

        largest, median_other = get_coefficient_summary(
            pipeline
        )

        rows.append({
            "variant": variant,
            "test_auc": float(test_auc),
            "largest_abs_coefficient": largest,
            "median_abs_other_coefficients": median_other,
        })

    pd.DataFrame(rows).to_csv(
        OUTPUT_DIR / "leakage_model_comparison.csv",
        index=False,
    )


# ------------------------------------------------------------
# 3. Model-family comparison with cross-validation
# ------------------------------------------------------------

def get_models():
    models = [
        (
            "lr",
            LogisticRegression(
                max_iter=1000,
                random_state=RANDOM_STATE,
            ),
        ),

        (
            "knn_k3",
            KNeighborsClassifier(n_neighbors=3),
        ),
        (
            "knn_k5",
            KNeighborsClassifier(n_neighbors=5),
        ),
        (
            "knn_k7",
            KNeighborsClassifier(n_neighbors=7),
        ),
        (
            "knn_k9",
            KNeighborsClassifier(n_neighbors=9),
        ),
        (
            "knn_k11",
            KNeighborsClassifier(n_neighbors=11),
        ),
        (
            "knn_k7_manhattan",
            KNeighborsClassifier(n_neighbors=7, p=1),
        ),

        (
            "dt_entropy",
            DecisionTreeClassifier(
                criterion="entropy",
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "dt_gini",
            DecisionTreeClassifier(
                criterion="gini",
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "dt_entropy_d4",
            DecisionTreeClassifier(
                criterion="entropy",
                max_depth=4,
                random_state=RANDOM_STATE,
            ),
        ),

        (
            "rf_10",
            RandomForestClassifier(
                n_estimators=10,
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "rf_20",
            RandomForestClassifier(
                n_estimators=20,
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "rf_50",
            RandomForestClassifier(
                n_estimators=50,
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "rf_100",
            RandomForestClassifier(
                n_estimators=100,
                random_state=RANDOM_STATE,
            ),
        ),

        (
            "gb_lr0.1",
            GradientBoostingClassifier(
                learning_rate=0.1,
                max_depth=3,
                n_estimators=100,
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "gb_lr0.5",
            GradientBoostingClassifier(
                learning_rate=0.5,
                max_depth=3,
                n_estimators=100,
                random_state=RANDOM_STATE,
            ),
        ),
    ]

    return models


def write_model_comparison(X_train, y_train):
    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    scoring = {
        "f1": "f1",
        "auc": "roc_auc",
        "accuracy": "accuracy",
    }

    rows = []

    for name, model in get_models():
        pipeline = make_pipeline(model)

        result = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=True,
            n_jobs=1,
        )

        auc_mean = float(np.mean(result["test_auc"]))
        auc_std = sample_std(result["test_auc"])

        rows.append({
            "model": name,
            "cv_f1_mean": float(np.mean(result["test_f1"])),
            "cv_f1_std": sample_std(result["test_f1"]),
            "cv_auc_mean": auc_mean,
            "cv_auc_std": auc_std,
            "cv_auc_low": auc_mean - 2.0 * auc_std,
            "cv_auc_high": auc_mean + 2.0 * auc_std,
            "cv_accuracy_mean": float(
                np.mean(result["test_accuracy"])
            ),
            "train_accuracy_mean": float(
                np.mean(result["train_accuracy"])
            ),
            "fit_seconds_mean": float(
                np.mean(result["fit_time"])
            ),
        })

    pd.DataFrame(rows).to_csv(
        OUTPUT_DIR / "model_comparison.csv",
        index=False,
    )


# ------------------------------------------------------------
# 4. Imbalance handling
# ------------------------------------------------------------

def evaluate_predictions(y_true, predictions, probabilities):
    return {
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_true, probabilities)
        ),
    }


def write_imbalance_comparison(
    X_train,
    X_test,
    y_train,
    y_test,
):
    rows = []

    # Strategy A: no correction.
    plain_pipeline = make_pipeline(
        LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        )
    )

    plain_pipeline.fit(X_train, y_train)

    plain_probabilities = plain_pipeline.predict_proba(
        X_test
    )[:, 1]

    plain_predictions = (
        plain_probabilities >= 0.5
    ).astype(int)

    rows.append({
        "strategy": "none",
        **evaluate_predictions(
            y_test,
            plain_predictions,
            plain_probabilities,
        ),
    })

    # Strategy B: class_weight="balanced".
    balanced_pipeline = make_pipeline(
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )
    )

    balanced_pipeline.fit(X_train, y_train)

    balanced_probabilities = (
        balanced_pipeline.predict_proba(X_test)[:, 1]
    )

    balanced_predictions = (
        balanced_probabilities >= 0.5
    ).astype(int)

    rows.append({
        "strategy": "class_weight_balanced",
        **evaluate_predictions(
            y_test,
            balanced_predictions,
            balanced_probabilities,
        ),
    })

    # Strategy C: SMOTE.
    # Fit imputation and scaling on training rows only.
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_train_imputed = imputer.fit_transform(X_train)
    X_test_imputed = imputer.transform(X_test)

    X_train_scaled = scaler.fit_transform(X_train_imputed)
    X_test_scaled = scaler.transform(X_test_imputed)

    smote = SMOTE(random_state=RANDOM_STATE)

    X_smote, y_smote = smote.fit_resample(
        X_train_scaled,
        y_train,
    )

    # SMOTE is applied only to the scaled training rows.
    smote_model = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
    )

    smote_model.fit(X_smote, y_smote)

    smote_probabilities = smote_model.predict_proba(
        X_test_scaled
    )[:, 1]

    smote_predictions = (
        smote_probabilities >= 0.5
    ).astype(int)

    rows.append({
        "strategy": "smote",
        **evaluate_predictions(
            y_test,
            smote_predictions,
            smote_probabilities,
        ),
    })

    pd.DataFrame(rows).to_csv(
        OUTPUT_DIR / "imbalance_comparison.csv",
        index=False,
    )

    return len(X_smote), int(np.sum(y_smote))


# ------------------------------------------------------------
# 5. Threshold selection by financial value
# ------------------------------------------------------------

def calculate_threshold_metrics(
    y_true,
    probabilities,
    threshold,
    contact_cost,
):
    predictions = (
        probabilities >= threshold
    ).astype(int)

    tp = int(np.sum((predictions == 1) & (y_true == 1)))
    fp = int(np.sum((predictions == 1) & (y_true == 0)))
    fn = int(np.sum((predictions == 0) & (y_true == 1)))

    precision = (
        tp / (tp + fp)
        if tp + fp > 0
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0
        else 0.0
    )

    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    net_value = (
        tp * RETENTION_RATE * RETAINED_SUBSCRIBER_VALUE_INR
        - (tp + fp) * contact_cost
    )

    return {
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "net_value_inr": float(net_value),
    }


def write_threshold_outputs(y_test, probabilities):
    rows = []

    for threshold in THRESHOLDS:
        rows.append(
            calculate_threshold_metrics(
                y_test.to_numpy(),
                probabilities,
                threshold,
                CONTACT_COST_INR,
            )
        )

    threshold_df = pd.DataFrame(rows)

    threshold_df.to_csv(
        OUTPUT_DIR / "threshold_table.csv",
        index=False,
    )

    # np.argmax returns the first maximum. Since thresholds
    # are ascending, ties are resolved in favour of the lower one.
    net_value_index = int(
        np.argmax(threshold_df["net_value_inr"].to_numpy())
    )

    # Resolve F1 ties in favour of the lower threshold.
    f1_index = int(
        np.argmax(threshold_df["f1"].to_numpy())
    )

    chosen_net = threshold_df.iloc[net_value_index]
    chosen_f1 = threshold_df.iloc[f1_index]

    # Recompute net value using doubled contact cost.
    doubled_cost_rows = [
        calculate_threshold_metrics(
            y_test.to_numpy(),
            probabilities,
            threshold,
            CONTACT_COST_DOUBLED_INR,
        )
        for threshold in THRESHOLDS
    ]

    doubled_cost_df = pd.DataFrame(doubled_cost_rows)

    doubled_index = int(
        np.argmax(doubled_cost_df["net_value_inr"].to_numpy())
    )

    chosen_doubled = doubled_cost_df.iloc[doubled_index]

    result = {
        "threshold": float(chosen_net["threshold"]),
        "net_value_inr": float(chosen_net["net_value_inr"]),
        "f1_optimal_threshold": float(chosen_f1["threshold"]),
        "net_value_at_f1_optimal_inr": float(
            chosen_f1["net_value_inr"]
        ),
        "doubled_contact_cost_threshold": float(
            chosen_doubled["threshold"]
        ),
        "doubled_contact_cost_net_value_inr": float(
            chosen_doubled["net_value_inr"]
        ),
    }

    write_json(
        OUTPUT_DIR / "chosen_threshold.json",
        result,
    )

    return result["threshold"]


# ------------------------------------------------------------
# 6. Coefficients and out-of-fold churn scores
# ------------------------------------------------------------

def write_coefficients(
    X_train,
    y_train,
):
    pipeline = make_pipeline(
        LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        )
    )

    pipeline.fit(X_train, y_train)

    coefficients = (
        pipeline.named_steps["model"].coef_.ravel()
    )

    coefficient_df = pd.DataFrame({
        "feature": X_train.columns,
        "coefficient": coefficients,
    })

    coefficient_df.to_csv(
        OUTPUT_DIR / "lr_coefficients.csv",
        index=False,
    )


def write_churn_scores(df, X, y, threshold):
    pipeline = make_pipeline(
        LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        )
    )

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    # Every subscriber receives a probability from a model
    # that did not train on that subscriber.
    oof_probabilities = cross_val_predict(
        pipeline,
        X,
        y,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    oof_auc = roc_auc_score(
        y,
        oof_probabilities,
    )

    risk_bands = np.where(
        oof_probabilities >= threshold,
        "High",
        np.where(
            oof_probabilities >= threshold / 2.0,
            "Medium",
            "Low",
        ),
    )

    scores = pd.DataFrame({
        "subscriber_id": df["subscriber_id"].to_numpy(),
        "churn_probability": np.round(
            oof_probabilities,
            4,
        ),
        "risk_band": risk_bands,
    })

    scores.to_csv(
        OUTPUT_DIR / "churn_scores.csv",
        index=False,
    )

    rows_per_band = {}
    churn_rate_per_band = {}

    for band in ["High", "Medium", "Low"]:
        mask = risk_bands == band

        rows_per_band[band] = int(np.sum(mask))

        if np.sum(mask) == 0:
            churn_rate_per_band[band] = 0.0
        else:
            churn_rate_per_band[band] = float(
                y.to_numpy()[mask].mean()
            )

    summary = {
        "oof_roc_auc": float(oof_auc),
        "threshold": float(threshold),
        "rows_per_band": rows_per_band,
        "churn_rate_per_band": churn_rate_per_band,
    }

    write_json(
        OUTPUT_DIR / "churn_scores_summary.json",
        summary,
    )


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Loading Part B feature table...")
    df, X, y = load_data()

    print(f"Subscribers: {len(df)}")
    print(f"Churners: {int(y.sum())}")
    print(f"Encoded features: {X.shape[1]}")

    X_train, X_test, y_train, y_test = split_data(X, y)

    print("Writing split and baseline...")
    # Filled in after SMOTE is performed.
    smote_train_rows = 0
    smote_train_churners = 0

    print("Scanning for leakage...")
    write_leakage_scan(df)

    print("Comparing clean and leakage models...")
    write_leakage_model_comparison(
        df,
        X,
        X_train,
        X_test,
        y_train,
        y_test,
    )

    print("Comparing 16 model families with cross-validation...")
    write_model_comparison(X_train, y_train)

    print("Comparing imbalance strategies...")
    (
        smote_train_rows,
        smote_train_churners,
    ) = write_imbalance_comparison(
        X_train,
        X_test,
        y_train,
        y_test,
    )

    write_split_and_baseline(
        y_train,
        y_test,
        smote_train_rows,
        smote_train_churners,
    )

    print("Fitting plain logistic regression for threshold selection...")
    threshold_model = make_pipeline(
        LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        )
    )

    threshold_model.fit(X_train, y_train)

    test_probabilities = threshold_model.predict_proba(
        X_test
    )[:, 1]

    print("Selecting outreach threshold...")
    chosen_threshold = write_threshold_outputs(
        y_test,
        test_probabilities,
    )

    print("Writing logistic regression coefficients...")
    write_coefficients(
        X_train,
        y_train,
    )

    print("Generating out-of-fold churn scores...")
    write_churn_scores(
        df,
        X,
        y,
        chosen_threshold,
    )

    print()
    print("Part D completed.")
    print(f"Chosen outreach threshold: {chosen_threshold:.2f}")
    print("Generated files:")

    output_files = [
        "split_and_baseline.json",
        "leakage_scan.csv",
        "leakage_model_comparison.csv",
        "model_comparison.csv",
        "imbalance_comparison.csv",
        "threshold_table.csv",
        "chosen_threshold.json",
        "lr_coefficients.csv",
        "churn_scores.csv",
        "churn_scores_summary.json",
    ]

    for filename in output_files:
        print(f"  outputs/{filename}")


if __name__ == "__main__":
    main()
