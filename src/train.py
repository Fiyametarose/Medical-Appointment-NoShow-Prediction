import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    average_precision_score,
)
from sklearn.model_selection import (
    GroupShuffleSplit,
    GridSearchCV,
    StratifiedGroupKFold,
    cross_val_predict,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["ScheduledDay"] = pd.to_datetime(
        result["ScheduledDay"], errors="coerce", utc=True
    )
    result["AppointmentDay"] = pd.to_datetime(
        result["AppointmentDay"], errors="coerce", utc=True
    )
    result["WaitingDays"] = (
        result["AppointmentDay"].dt.normalize()
        - result["ScheduledDay"].dt.normalize()
    ).dt.days
    result["WaitingDays"] = result["WaitingDays"].where(
        result["WaitingDays"] >= 0, pd.NA
    )
    result["ScheduledWeekday"] = result["ScheduledDay"].dt.weekday
    result["Age"] = result["Age"].where(result["Age"].ge(0), pd.NA)
    result["Handcap"] = result["Handcap"].clip(lower=0, upper=2)
    result["NoShow"] = result["No-show"].map({"No": 0, "Yes": 1})
    if result["NoShow"].isna().any():
        raise ValueError("Unexpected target values")
    return result


def select_threshold(y_true, probabilities):
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    f1 = 2 * precision[:-1] * recall[:-1] / (
        precision[:-1] + recall[:-1] + 1e-12
    )
    index = f1.argmax()
    return float(thresholds[index]), float(f1[index])


def metrics_at_threshold(y_true, probabilities, threshold):
    prediction = (np.asarray(probabilities) >= threshold).astype(int)
    confusion = confusion_matrix(y_true, prediction, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(y_true, prediction)),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, prediction)
        ),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "confusion_matrix": confusion.tolist(),
    }


def train(data_path: Path, output_dir: Path) -> dict:
    raw = pd.read_csv(data_path)
    frame = engineer_features(raw)
    feature_columns = [
        "Gender",
        "Age",
        "Neighbourhood",
        "Scholarship",
        "Hipertension",
        "Diabetes",
        "Alcoholism",
        "Handcap",
        "SMS_received",
        "WaitingDays",
        "ScheduledWeekday",
    ]
    X = frame[feature_columns]
    y = frame["NoShow"].astype(int)
    groups = frame["PatientId"]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_index, test_index = next(splitter.split(X, y, groups=groups))
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]
    train_groups = groups.iloc[train_index]

    categorical = ["Gender", "Neighbourhood"]
    numeric = [name for name in feature_columns if name not in categorical]
    preprocessor = ColumnTransformer([
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical,
        ),
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numeric,
        ),
    ])

    imbalanced_knn = ImbPipeline([
        ("preprocess", preprocessor),
        ("smote", SMOTE(random_state=42)),
        ("model", KNeighborsClassifier(metric="euclidean")),
    ])
    cv = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=42)
    search = GridSearchCV(
        imbalanced_knn,
        {"model__n_neighbors": [5, 15]},
        scoring="balanced_accuracy",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train, groups=train_groups)

    oof_probability = cross_val_predict(
        search.best_estimator_,
        X_train,
        y_train,
        cv=cv,
        groups=train_groups,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]
    threshold, threshold_f1 = select_threshold(y_train, oof_probability)
    test_probability = search.best_estimator_.predict_proba(X_test)[:, 1]
    test_metrics = metrics_at_threshold(y_test, test_probability, threshold)

    baseline_prediction = pd.Series(0, index=y_test.index)
    baseline_metrics = {
        "accuracy": float(accuracy_score(y_test, baseline_prediction)),
        "precision": float(
            precision_score(y_test, baseline_prediction, zero_division=0)
        ),
        "recall": float(recall_score(y_test, baseline_prediction, zero_division=0)),
        "f1": float(f1_score(y_test, baseline_prediction, zero_division=0)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_test, baseline_prediction)
        ),
        "pr_auc": float(average_precision_score(y_test, pd.Series(0, index=y_test.index))),
        "confusion_matrix": confusion_matrix(
            y_test, baseline_prediction, labels=[0, 1]
        ).tolist(),
    }

    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    xgb_importance_pipeline = ImbPipeline([
        ("preprocess", preprocessor),
        ("model", xgb),
    ])
    xgb_importance_pipeline.fit(X_train, y_train)
    encoded_names = (
        xgb_importance_pipeline.named_steps["preprocess"]
        .get_feature_names_out()
        .tolist()
    )
    importances = xgb_importance_pipeline.named_steps["model"].feature_importances_

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(search.best_estimator_, output_dir / "knn_model.joblib")

    metrics = {
        "dataset": "Kaggle Medical Appointment No Shows",
        "dataset_version": 5,
        "license": "CC BY-NC-SA 4.0",
        "n_rows": int(len(frame)),
        "n_patients": int(groups.nunique()),
        "split": "20 percent patient-group holdout",
        "random_seed": 42,
        "target": "1 means the patient did not show",
        "best_params": search.best_params_,
        "cv_balanced_accuracy": float(search.best_score_),
        "threshold_selected_with_training_oof": {
            "threshold": threshold,
            "training_oof_f1": threshold_f1,
        },
        "knn_test": test_metrics,
        "majority_baseline_test": baseline_metrics,
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    sns.set_theme(style="whitegrid")
    precision, recall, _ = precision_recall_curve(y_test, test_probability)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(recall, precision)
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall Curve")
    fig.tight_layout()
    fig.savefig(output_dir / "precision_recall_curve.png", dpi=150)
    plt.close(fig)

    confusion = test_metrics["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        confusion,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Showed", "No-show"],
        yticklabels=["Showed", "No-show"],
        ax=ax,
    )
    ax.set(xlabel="Predicted", ylabel="Actual")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    importance_frame = pd.DataFrame({
        "feature": encoded_names,
        "importance": importances,
    }).sort_values("importance", ascending=False).head(20)
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.barplot(
        data=importance_frame,
        x="importance",
        y="feature",
        ax=ax,
    )
    ax.set(title="XGBoost Feature Importance")
    fig.tight_layout()
    fig.savefig(output_dir / "xgboost_feature_importance.png", dpi=150)
    plt.close(fig)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/raw/KaggleV2-May-2016.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results"),
    )
    args = parser.parse_args()
    print(json.dumps(train(args.data, args.output), indent=2))
