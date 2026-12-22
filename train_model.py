"""Train the regression and demand-alert pipelines for the OEL project."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
    precision_score, recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "hour.csv"
MODEL_DIR = ROOT / "model"
OUTPUT_DIR = ROOT / "outputs"
CUTOFF = 100
SEED = 42

# Use only information known when planning. Do not include the ID/date or
# casual/registered counts because those two fields sum to the target cnt.
CATEGORICAL_FEATURES = [
    "season", "yr", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit"
]
NUMERIC_FEATURES = ["temp", "hum", "windspeed"]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET = "cnt"


def make_preprocessor() -> ColumnTransformer:
    categorical = Pipeline([
        ("fill", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    numeric = Pipeline([
        ("fill", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([
        ("categorical", categorical, CATEGORICAL_FEATURES),
        ("numeric", numeric, NUMERIC_FEATURES),
    ])


def make_pipeline(estimator) -> Pipeline:
    return Pipeline([("preprocess", make_preprocessor()), ("model", estimator)])


def class_scores(y_true, y_pred) -> dict:
    return {
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Place the UCI hourly CSV at: {DATA_PATH}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    df["dteday"] = pd.to_datetime(df["dteday"])
    df = df.sort_values(["dteday", "hr", "instant"]).reset_index(drop=True)

    print("DATA INSPECTION")
    print(f"Rows and columns: {df.shape}")
    print("Missing cells:", int(df.isna().sum().sum()))
    print("Exact duplicate rows:", int(df.duplicated().sum()))
    print("Target unit: bikes rented per hour (cnt)")
    print(f"Binary cutoff: cnt >= {CUTOFF}")

    # Each row is an hourly observation. Preserve repeated counts in different
    # hours: those represent different real observations. No rows are dropped.
    X = df[FEATURES].copy()
    y = df[TARGET].astype(float)
    y_class = (y >= CUTOFF).astype(int)

    n = len(df)
    train_end = int(n * 0.60)
    val_end = int(n * 0.80)
    train_idx = np.arange(0, train_end)
    val_idx = np.arange(train_end, val_end)
    test_idx = np.arange(val_end, n)

    X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
    X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
    yc_train, yc_val, yc_test = y_class.iloc[train_idx], y_class.iloc[val_idx], y_class.iloc[test_idx]

    print("\nCHRONOLOGICAL SPLIT (60/20/20)")
    split_count_rows = []
    for name, labels in [("Train", yc_train), ("Validation", yc_val), ("Test", yc_test)]:
        counts = labels.value_counts().sort_index().to_dict()
        print(f"{name}: n={len(labels)}, below cutoff={counts.get(0, 0)}, at/above cutoff={counts.get(1, 0)}")
        split_count_rows.append({"partition": name, "rows": len(labels), "below_100": counts.get(0, 0), "100_or_more": counts.get(1, 0)})
    pd.DataFrame(split_count_rows).to_csv(OUTPUT_DIR / "split_class_counts.csv", index=False)

    # Regression baseline: always predict the median hourly rentals in training.
    baseline = DummyRegressor(strategy="median")
    baseline.fit(np.zeros((len(y_train), 1)), y_train)
    baseline_val = baseline.predict(np.zeros((len(y_val), 1)))

    reg_val_model = make_pipeline(LinearRegression())
    reg_val_model.fit(X_train, y_train)
    # A rental count cannot be negative; floor physically impossible linear
    # estimates at zero before reporting or returning them to the website.
    reg_val_pred = np.maximum(0.0, reg_val_model.predict(X_val))
    regression_validation = {
        "baseline_training_median": {
            "prediction": float(np.median(y_train)),
            "validation_mae_bikes": float(mean_absolute_error(y_val, baseline_val)),
        },
        "linear_regression": {
            "validation_mae_bikes": float(mean_absolute_error(y_val, reg_val_pred)),
        },
    }
    print("\nREGRESSION VALIDATION")
    print(f"Training median baseline MAE: {regression_validation['baseline_training_median']['validation_mae_bikes']:.2f} bikes/hour")
    print(f"Linear Regression validation MAE: {regression_validation['linear_regression']['validation_mae_bikes']:.2f} bikes/hour")

    # Each classifier is fitted on the training partition only. Recall is the
    # primary validation metric because missed high-demand hours can mean a
    # shortage; precision is reported to show the cost of unnecessary alerts.
    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced", random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, min_samples_leaf=12, class_weight="balanced", random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=250, min_samples_leaf=4, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED),
        "Support Vector Machine (SVM)": SVC(C=1.0, kernel="rbf", class_weight="balanced"),
    }
    val_models = {}
    rows = []
    for name, estimator in classifiers.items():
        pipe = make_pipeline(estimator)
        pipe.fit(X_train, yc_train)
        pred = pipe.predict(X_val)
        scores = class_scores(yc_val, pred)
        val_models[name] = pipe
        rows.append({"Classifier": name, "Validation recall": scores["recall"], "Validation precision": scores["precision"], "Validation F1": scores["f1"], "Validation accuracy": scores["accuracy"]})
    validation_table = pd.DataFrame(rows).sort_values(["Validation recall", "Validation precision"], ascending=False)
    validation_table.to_csv(OUTPUT_DIR / "validation_comparison.csv", index=False)
    print("\nCLASSIFIER VALIDATION COMPARISON")
    print(validation_table.to_string(index=False, formatters={c: "{:.3f}".format for c in validation_table.columns if c != "Classifier"}))
    selected_name = str(validation_table.iloc[0]["Classifier"])
    print(f"Selected classifier (highest recall; precision breaks ties): {selected_name}")

    # Once selection is complete, refit the chosen estimators on train+validation.
    # Test is opened only for the final evaluation.
    X_trainval = pd.concat([X_train, X_val], axis=0)
    y_trainval = pd.concat([y_train, y_val], axis=0)
    yc_trainval = pd.concat([yc_train, yc_val], axis=0)
    final_reg = make_pipeline(LinearRegression())
    final_reg.fit(X_trainval, y_trainval)
    final_clf = make_pipeline(classifiers[selected_name])
    final_clf.fit(X_trainval, yc_trainval)

    reg_test_pred = np.maximum(0.0, final_reg.predict(X_test))
    clf_test_pred = final_clf.predict(X_test)
    reg_test_mae = float(mean_absolute_error(y_test, reg_test_pred))
    reg_test_median = float(np.median(y_trainval))
    baseline_test_mae = float(mean_absolute_error(y_test, np.full(len(y_test), reg_test_median)))
    cls_test_scores = class_scores(yc_test, clf_test_pred)
    cm = confusion_matrix(yc_test, clf_test_pred, labels=[0, 1])

    test_metrics = {
        "test_rows": int(len(test_idx)),
        "regression": {
            "model": "Linear Regression",
            "test_mae_bikes_per_hour": reg_test_mae,
            "training_median_baseline_mae_bikes_per_hour": baseline_test_mae,
            "training_median_baseline_prediction": reg_test_median,
        },
        "classification": {
            "selected_model": selected_name,
            "cutoff_bikes_per_hour": CUTOFF,
            "positive_class": "High demand (100 or more rentals)",
            **{f"test_{k}": v for k, v in cls_test_scores.items()},
            "confusion_matrix_labels": ["Below 100", "100 or more"],
            "confusion_matrix": cm.tolist(),
        },
    }
    with (OUTPUT_DIR / "test_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)
    pd.DataFrame(cm, index=["Actual below 100", "Actual 100 or more"], columns=["Predicted below 100", "Predicted 100 or more"]).to_csv(OUTPUT_DIR / "confusion_matrix.csv")
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Below 100", "100 or more"])
    ax.set_yticks([0, 1], labels=["Below 100", "100 or more"])
    ax.set_xlabel("Predicted class"); ax.set_ylabel("Actual class")
    ax.set_title("Test Confusion Matrix — Logistic Regression")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=12)
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=180); plt.close(fig)
    test_predictions = X_test.copy()
    test_predictions.insert(0, "actual_rentals", y_test.to_numpy())
    test_predictions["estimated_rentals"] = reg_test_pred
    test_predictions["actual_high_demand"] = yc_test.to_numpy()
    test_predictions["predicted_high_demand"] = clf_test_pred
    test_predictions.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

    # Save a compact, reproducible bundle with pipelines, input schema, target,
    # units, cutoff, class labels, chosen model and split strategy.
    bundle = {
        "regression_pipeline": final_reg,
        "classifier_pipeline": final_clf,
        "regression_model_name": "Linear Regression",
        "classifier_model_name": selected_name,
        "feature_columns": FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "target_column": TARGET,
        "target_unit": "bikes rented per hour",
        "cutoff": CUTOFF,
        "class_labels": {0: "Below 100 rentals", 1: "High demand (100 or more rentals)"},
        "split_strategy": "Chronological 60% train / 20% validation / 20% test; final pipelines refit on train+validation.",
        "random_seed": SEED,
        "test_metrics": test_metrics,
    }
    dump(bundle, MODEL_DIR / "models.joblib")

    # Reproducible grouped summary plot requested for the Pandas investigation.
    plot_df = df.groupby("hr", as_index=False)["cnt"].mean()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(plot_df["hr"], plot_df["cnt"], marker="o", linewidth=2, color="#157A8A")
    ax.axhline(CUTOFF, color="#C44536", linestyle="--", label="100-rental alert cutoff")
    ax.set(title="Average Bike Rentals by Hour", xlabel="Hour of day (0–23)", ylabel="Average rentals per hour")
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "average_rentals_by_hour.png", dpi=180)
    plt.close(fig)

    demo_examples = [
        ("Low-demand example", {"season": 4, "yr": 0, "mnth": 1, "hr": 4, "holiday": 0, "weekday": 0, "workingday": 0, "weathersit": 1, "temp": (-5 + 8) / 47, "hum": .30, "windspeed": 0 / 67}),
        ("High-demand example", {"season": 2, "yr": 1, "mnth": 6, "hr": 8, "holiday": 0, "weekday": 2, "workingday": 1, "weathersit": 1, "temp": (20 + 8) / 47, "hum": .60, "windspeed": 10 / 67}),
        ("Models disagree example", {"season": 2, "yr": 1, "mnth": 7, "hr": 4, "holiday": 0, "weekday": 2, "workingday": 1, "weathersit": 1, "temp": (25 + 8) / 47, "hum": .50, "windspeed": 10 / 67}),
    ]
    demo_rows = []
    for name, values in demo_examples:
        demo_x = pd.DataFrame([values], columns=FEATURES)
        estimate = float(max(0.0, final_reg.predict(demo_x)[0]))
        alert = int(final_clf.predict(demo_x)[0])
        demo_rows.append({"scenario": name, **values, "estimated_rentals_bikes_per_hour": estimate, "alert_class": alert, "alert_text": "High demand" if alert else "Below cutoff"})
    pd.DataFrame(demo_rows).to_csv(OUTPUT_DIR / "demo_checks.csv", index=False)

    print("\nFINAL TEST RESULTS")
    print(f"Linear Regression MAE: {reg_test_mae:.2f} bikes/hour")
    print(f"Median baseline MAE: {baseline_test_mae:.2f} bikes/hour")
    print("Selected classifier:", selected_name)
    print("Test recall: {:.3f}; precision: {:.3f}; F1: {:.3f}; accuracy: {:.3f}".format(cls_test_scores["recall"], cls_test_scores["precision"], cls_test_scores["f1"], cls_test_scores["accuracy"]))
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print(cm)
    print(f"\nSaved pipeline bundle: {MODEL_DIR / 'models.joblib'}")
    print(f"Saved metrics and chart: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
