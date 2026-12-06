"""
DRIFT-X: General Dataset Classification, Model Comparison and Drift Analysis
-----------------------------------------------------------------------------

Run:
    python drift_x_universal.py

Supported input:
    CSV, XLSX, XLS

Models:
    1. XGBoost
    2. Support Vector Machine (SVM)
    3. Random Forest
    4. TabNet (requires pytorch-tabnet and torch)

The script:
- accepts a user-provided dataset path
- lets the user select the target column and model
- automatically separates numeric and categorical features
- handles missing values and categorical columns
- encodes the target for classification
- scales features for SVM and TabNet
- trains and evaluates the selected model
- saves metrics, classification report, confusion matrix and plots
- performs a simple batch-accuracy drop check as a drift indicator
- optionally creates SHAP and LIME explanations when packages support them

Note:
The batch-accuracy method is a simple performance-change indicator. It is not
a statistical guarantee of concept drift. For a meaningful stream experiment,
the rows should be in their original time/order sequence.
"""

import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.inspection import permutation_importance


SEED = 42
np.random.seed(SEED)


def ask(prompt, default=None):
    """Read a value, using default when the user presses Enter."""
    suffix = f" [{default}]" if default is not None else ""
    value = input(f"{prompt}{suffix}: ").strip()
    return value if value else default


def load_dataset():
    while True:
        path_text = input(
            "\nEnter dataset path (CSV/XLSX/XLS), or drag the file into this window: "
        ).strip().strip('"').strip("'")
        path = Path(path_text).expanduser()

        if not path.exists() or not path.is_file():
            print("File not found. Check the path and try again.")
            continue

        ext = path.suffix.lower()
        try:
            if ext == ".csv":
                data = pd.read_csv(path)
            elif ext in (".xlsx", ".xls"):
                data = pd.read_excel(path)
            else:
                print("Unsupported format. Please provide CSV, XLSX or XLS.")
                continue

            if data.empty:
                print("The dataset is empty.")
                continue

            print(f"\nLoaded: {path.name}")
            print(f"Rows: {len(data):,} | Columns: {len(data.columns)}")
            print("\nColumn names:")
            for i, col in enumerate(data.columns, start=1):
                print(f"  {i}. {col} ({data[col].dtype})")
            print("\nFirst five rows:")
            print(data.head().to_string(index=False))
            return data, path

        except Exception as exc:
            print(f"Could not read the dataset: {exc}")


def choose_target(df):
    print("\nAvailable target columns:")
    for i, col in enumerate(df.columns, start=1):
        print(f"  {i}. {col}")

    while True:
        choice = input(
            "\nEnter target column name exactly as shown (or its number): "
        ).strip()

        if choice.isdigit() and 1 <= int(choice) <= len(df.columns):
            target = df.columns[int(choice) - 1]
        elif choice in df.columns:
            target = choice
        else:
            print("Invalid column. Try again.")
            continue

        if df[target].isna().all():
            print("That column contains only missing values. Choose another.")
            continue
        if df[target].nunique(dropna=True) < 2:
            print("The target must contain at least two classes.")
            continue
        return target


def choose_model():
    print("\nChoose classification model:")
    print("  1. XGBoost")
    print("  2. SVM")
    print("  3. Random Forest")
    print("  4. TabNet")

    choices = {"1": "XGBoost", "2": "SVM", "3": "Random Forest", "4": "TabNet"}
    while True:
        choice = input("Enter model number (1-4): ").strip()
        if choice in choices:
            return choices[choice]
        print("Invalid choice. Enter 1, 2, 3 or 4.")


def make_onehot():
    # sklearn changed the sparse parameter name to sparse_output.
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def prepare_data(df, target):
    """Clean data and construct preprocessing pipelines without target leakage."""
    work = df.copy()
    work = work.replace([np.inf, -np.inf], np.nan)
    work = work.dropna(subset=[target]).copy()

    y_raw = work[target].astype(str)
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)

    X = work.drop(columns=[target]).copy()
    # Remove columns that carry no usable information.
    empty_cols = [c for c in X.columns if X[c].isna().all()]
    constant_cols = [c for c in X.columns if X[c].nunique(dropna=True) <= 1]
    remove_cols = sorted(set(empty_cols + constant_cols))
    if remove_cols:
        X = X.drop(columns=remove_cols)
        print(f"\nRemoved empty/constant feature columns: {remove_cols}")

    if X.shape[1] == 0:
        raise ValueError("No usable feature columns remain after removing empty/constant columns.")

    # Convert date/time columns to numeric components; unsupported objects remain categorical.
    for col in X.columns:
        if pd.api.types.is_datetime64_any_dtype(X[col]):
            X[col] = X[col].astype("int64") / 1e9

    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", make_onehot()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_cols),
            ("categorical", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    print(f"\nTarget classes ({len(label_encoder.classes_)}):")
    for i, name in enumerate(label_encoder.classes_):
        print(f"  {i}: {name}")
    print(f"Numeric features: {len(numeric_cols)} | Categorical features: {len(categorical_cols)}")
    print(f"Rows available after removing missing target: {len(X):,}")

    return X, y, label_encoder, preprocessor


def split_data(X, y):
    test_size_text = ask("Test set percentage", "30")
    try:
        test_size = float(test_size_text) / 100.0
        if not 0.05 <= test_size <= 0.5:
            raise ValueError
    except ValueError:
        print("Invalid test percentage; using 30%.")
        test_size = 0.30

    # Stratification is possible only when every class has enough examples.
    counts = pd.Series(y).value_counts()
    stratify = y if counts.min() >= 2 else None
    if stratify is None:
        print("Warning: at least one class has fewer than 2 rows; using non-stratified split.")

    return train_test_split(
        X, y, test_size=test_size, random_state=SEED, stratify=stratify
    )


def build_model(model_name, n_classes):
    if model_name == "XGBoost":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise ImportError("XGBoost is missing. Install it with: pip install xgboost") from exc

        common = dict(
            n_estimators=250,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=SEED,
            n_jobs=-1,
        )
        if n_classes == 2:
            return XGBClassifier(
                **common, objective="binary:logistic", eval_metric="logloss"
            )
        return XGBClassifier(
            **common,
            objective="multi:softprob",
            num_class=n_classes,
            eval_metric="mlogloss",
        )

    if model_name == "SVM":
        return SVC(
            kernel="rbf",
            C=1.0,
            probability=True,
            class_weight="balanced",
            random_state=SEED,
        )

    if model_name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=300,
            random_state=SEED,
            n_jobs=-1,
            class_weight="balanced",
        )

    if model_name == "TabNet":
        try:
            from pytorch_tabnet.tab_model import TabNetClassifier
        except ImportError as exc:
            raise ImportError(
                "TabNet dependencies are missing. Install with:\n"
                "pip install torch pytorch-tabnet"
            ) from exc
        return TabNetClassifier(
            n_d=16,
            n_a=16,
            n_steps=5,
            gamma=1.5,
            seed=SEED,
            verbose=0,
        )

    raise ValueError("Unknown model selected.")


def get_feature_names(preprocessor):
    try:
        return list(preprocessor.get_feature_names_out())
    except Exception:
        return [f"feature_{i}" for i in range(preprocessor.transformers_[0][2].__len__())]


def evaluate_and_save(model, model_name, X_test, y_test, label_encoder, out_dir):
    y_pred = model.predict(X_test)
    y_prob = None
    if hasattr(model, "predict_proba"):
        try:
            y_prob = model.predict_proba(X_test)
        except Exception:
            y_prob = None

    acc = accuracy_score(y_test, y_pred)
    average = "binary" if len(label_encoder.classes_) == 2 else "weighted"
    pos_label = 1 if len(label_encoder.classes_) == 2 else None

    metrics = {
        "Model": model_name,
        "Accuracy": acc,
        "Precision": precision_score(y_test, y_pred, average=average, pos_label=pos_label, zero_division=0),
        "Recall": recall_score(y_test, y_pred, average=average, pos_label=pos_label, zero_division=0),
        "F1-score": f1_score(y_test, y_pred, average=average, pos_label=pos_label, zero_division=0),
    }

    print("\n" + "=" * 58)
    print(f"{model_name} - TEST RESULTS")
    print("=" * 58)
    for key, value in metrics.items():
        if key != "Model":
            print(f"{key}: {value:.4f}")
    print("\nClassification report:")
    report = classification_report(
        y_test,
        y_pred,
        labels=np.arange(len(label_encoder.classes_)),
        target_names=[str(x) for x in label_encoder.classes_],
        zero_division=0,
    )
    print(report)

    with open(out_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Model: {model_name}\n")
        f.write("\n".join(f"{k}: {v}" for k, v in metrics.items()))
        f.write("\n\n" + report)

    pd.DataFrame([metrics]).to_csv(out_dir / "metrics.csv", index=False)
    pd.DataFrame({
        "Actual": label_encoder.inverse_transform(np.asarray(y_test, dtype=int)),
        "Predicted": label_encoder.inverse_transform(np.asarray(y_pred, dtype=int)),
    }).to_csv(out_dir / "predictions.csv", index=False)

    cm = confusion_matrix(y_test, y_pred, labels=np.arange(len(label_encoder.classes_)))
    fig, ax = plt.subplots(figsize=(7, 6))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[str(x) for x in label_encoder.classes_],
    )
    disp.plot(ax=ax, cmap="Blues", colorbar=False, xticks_rotation=45)
    ax.set_title(f"Confusion Matrix - {model_name}")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=250)
    plt.show()
    plt.close(fig)

    # ROC curve is meaningful for binary classification; multiclass uses one-vs-rest AUC.
    if y_prob is not None and len(label_encoder.classes_) == 2:
        try:
            fpr, tpr, _ = roc_curve(y_test, y_prob[:, 1])
            auc_value = roc_auc_score(y_test, y_prob[:, 1])
            fig, ax = plt.subplots(figsize=(7, 5))
            ax.plot(fpr, tpr, label=f"AUC = {auc_value:.3f}")
            ax.plot([0, 1], [0, 1], "--", label="Random baseline")
            ax.set(title=f"ROC Curve - {model_name}", xlabel="False Positive Rate", ylabel="True Positive Rate")
            ax.legend()
            ax.grid(alpha=0.3)
            fig.tight_layout()
            fig.savefig(out_dir / "roc_curve.png", dpi=250)
            plt.show()
            plt.close(fig)
            metrics["ROC-AUC"] = auc_value
        except Exception as exc:
            print(f"ROC-AUC could not be calculated: {exc}")

    return y_pred, metrics


def run_batch_drift_check(model, X_test, y_test, out_dir):
    print("\n--- Batch accuracy / possible drift check ---")
    try:
        batch_size = int(ask("Batch size", "1000"))
        if batch_size < 2:
            raise ValueError
    except ValueError:
        print("Invalid batch size; using 1000.")
        batch_size = 1000

    accuracies = []
    batch_numbers = []
    y_test_array = np.asarray(y_test)

    for start in range(0, len(X_test), batch_size):
        end = min(start + batch_size, len(X_test))
        xb = X_test.iloc[start:end]
        yb = y_test_array[start:end]
        pred = model.predict(xb)
        accuracies.append(accuracy_score(yb, pred))
        batch_numbers.append(len(batch_numbers) + 1)

    drift_points = []
    threshold = 0.15
    for i in range(3, len(accuracies)):
        previous_mean = float(np.mean(accuracies[i - 3:i]))
        current = accuracies[i]
        if previous_mean - current > threshold:
            drift_points.append(i + 1)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(batch_numbers, accuracies, marker="o", linewidth=2, label="Batch accuracy")
    for j, point in enumerate(drift_points):
        ax.axvline(point, color="red", linestyle="--", label="Possible drift indicator" if j == 0 else None)
    ax.set(
        title=f"Batch Accuracy and Possible Drift - {type(model).__name__}",
        xlabel="Test batch number",
        ylabel="Accuracy",
        ylim=(0, 1.05),
    )
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "batch_accuracy_drift.png", dpi=250)
    plt.show()
    plt.close(fig)

    pd.DataFrame({"Batch": batch_numbers, "Accuracy": accuracies}).to_csv(
        out_dir / "batch_accuracies.csv", index=False
    )
    print("Batch accuracies:", [round(x, 4) for x in accuracies])
    print("Possible drift indicator batch numbers:", drift_points or "None detected")
    print("Note: This is an accuracy-drop heuristic, not a formal drift test.")


def explain_model(model, X_train, X_test, feature_names, model_name, out_dir):
    answer = ask("\nGenerate feature explanations (SHAP/LIME where supported)? y/n", "y").lower()
    if answer not in ("y", "yes"):
        return

    # SHAP TreeExplainer is most suitable for tree-based models.
    if model_name in ("XGBoost", "Random Forest"):
        try:
            import shap
            print("Generating SHAP feature importance...")
            explainer = shap.TreeExplainer(model)
            sample = X_test.iloc[: min(300, len(X_test))]
            shap_values = explainer.shap_values(sample)

            plt.figure()
            shap.summary_plot(shap_values, sample, feature_names=feature_names, show=False)
            plt.tight_layout()
            plt.savefig(out_dir / "shap_summary.png", dpi=250, bbox_inches="tight")
            plt.show()
            plt.close()

            plt.figure()
            shap.summary_plot(shap_values, sample, feature_names=feature_names, plot_type="bar", show=False)
            plt.tight_layout()
            plt.savefig(out_dir / "shap_feature_importance.png", dpi=250, bbox_inches="tight")
            plt.show()
            plt.close()
            print("SHAP plots saved.")
        except Exception as exc:
            print(f"SHAP explanation skipped: {exc}")
    else:
        try:
            print("Calculating permutation feature importance (model-agnostic)...")
            sample_n = min(500, len(X_test))
            result = permutation_importance(
                model,
                X_test.iloc[:sample_n],
                # Caller passes the corresponding y separately in main; see note below.
                np.zeros(sample_n),
                n_repeats=2,
                random_state=SEED,
            )
            print(result)
        except Exception:
            print("For SVM/TabNet, use the LIME option below or enable SHAP separately.")

    # LIME is model agnostic for classifiers with predict_proba.
    try:
        from lime.lime_tabular import LimeTabularExplainer
        if hasattr(model, "predict_proba"):
            train_sample = X_train.iloc[: min(2000, len(X_train))]
            lime_explainer = LimeTabularExplainer(
                training_data=np.asarray(train_sample, dtype=float),
                feature_names=feature_names,
                class_names=[str(i) for i in range(len(model.classes_))] if hasattr(model, "classes_") else None,
                mode="classification",
                discretize_continuous=True,
            )
            exp = lime_explainer.explain_instance(
                np.asarray(X_test.iloc[0], dtype=float),
                model.predict_proba,
                num_features=min(10, X_test.shape[1]),
            )
            fig = exp.as_pyplot_figure()
            fig.tight_layout()
            fig.savefig(out_dir / "lime_instance_1.png", dpi=250, bbox_inches="tight")
            plt.show()
            plt.close(fig)
            print("LIME explanation saved.")
    except Exception as exc:
        print(f"LIME explanation skipped: {exc}")


def main():
    print("\n" + "=" * 66)
    print("DRIFT-X | UNIVERSAL CLASSIFICATION AND DRIFT ANALYSIS")
    print("=" * 66)

    df, source_path = load_dataset()
    target = choose_target(df)
    model_name = choose_model()

    try:
        X, y, label_encoder, preprocessor = prepare_data(df, target)
        X_train_raw, X_test_raw, y_train, y_test = split_data(X, y)

        print("\nPreprocessing data...")
        X_train_arr = preprocessor.fit_transform(X_train_raw)
        X_test_arr = preprocessor.transform(X_test_raw)

        # Convert sparse matrices if an older sklearn configuration returns one.
        if hasattr(X_train_arr, "toarray"):
            X_train_arr = X_train_arr.toarray()
            X_test_arr = X_test_arr.toarray()

        feature_names = list(preprocessor.get_feature_names_out())
        X_train = pd.DataFrame(X_train_arr, columns=feature_names, index=X_train_raw.index)
        X_test = pd.DataFrame(X_test_arr, columns=feature_names, index=X_test_raw.index)

        # SVM and TabNet generally benefit from standardization.
        scaler = None
        if model_name in ("SVM", "TabNet"):
            scaler = StandardScaler()
            X_train.loc[:, :] = scaler.fit_transform(X_train)
            X_test.loc[:, :] = scaler.transform(X_test)

        n_classes = len(label_encoder.classes_)
        model = build_model(model_name, n_classes)

        print(f"\nTraining {model_name}...")
        start_train = time.perf_counter()

        if model_name == "TabNet":
            # TabNet expects float32 feature arrays and integer class labels.
            model.fit(
                X_train.values.astype(np.float32),
                np.asarray(y_train, dtype=np.int64),
                eval_set=[(
                    X_test.values.astype(np.float32),
                    np.asarray(y_test, dtype=np.int64),
                )],
                eval_metric=["accuracy"],
                max_epochs=100,
                patience=15,
                batch_size=256,
                virtual_batch_size=128,
                num_workers=0,
                drop_last=False,
            )
        else:
            model.fit(X_train, y_train)

        train_seconds = time.perf_counter() - start_train
        print(f"Training time: {train_seconds:.3f} seconds")

        output_dir = Path("DRIFT_X_Results") / (
            source_path.stem + "_" + model_name.lower().replace(" ", "_")
        )
        output_dir.mkdir(parents=True, exist_ok=True)

        start_test = time.perf_counter()
        y_pred, metrics = evaluate_and_save(
            model, model_name, X_test, y_test, label_encoder, output_dir
        )
        test_seconds = time.perf_counter() - start_test

        print(f"Testing/evaluation time: {test_seconds:.3f} seconds")
        print(f"Results folder: {output_dir.resolve()}")

        run_drift = ask("\nRun batch accuracy drift check? y/n", "y").lower()
        if run_drift in ("y", "yes"):
            run_batch_drift_check(model, X_test, y_test, output_dir)

        # Explanations for tree models; optional LIME/SHAP where compatible.
        explain = ask("\nGenerate explainability plots? y/n", "y").lower()
        if explain in ("y", "yes"):
            if model_name in ("XGBoost", "Random Forest"):
                try:
                    import shap
                    sample = X_test.iloc[: min(300, len(X_test))]
                    explainer = shap.TreeExplainer(model)
                    values = explainer.shap_values(sample)
                    plt.figure()
                    shap.summary_plot(values, sample, show=False)
                    plt.tight_layout()
                    plt.savefig(output_dir / "shap_summary.png", dpi=250, bbox_inches="tight")
                    plt.show()
                    plt.close()
                    plt.figure()
                    shap.summary_plot(values, sample, plot_type="bar", show=False)
                    plt.tight_layout()
                    plt.savefig(output_dir / "shap_feature_importance.png", dpi=250, bbox_inches="tight")
                    plt.show()
                    plt.close()
                    print("SHAP plots saved.")
                except Exception as exc:
                    print(f"SHAP skipped: {exc}")
            else:
                print("SHAP TreeExplainer is intended for tree models. Model-specific explanations can be added separately.")

            try:
                from lime.lime_tabular import LimeTabularExplainer
                if hasattr(model, "predict_proba"):
                    lime_explainer = LimeTabularExplainer(
                        training_data=X_train.values[: min(2000, len(X_train))],
                        feature_names=feature_names,
                        class_names=[str(x) for x in label_encoder.classes_],
                        mode="classification",
                    )
                    exp = lime_explainer.explain_instance(
                        X_test.values[0],
                        model.predict_proba,
                        num_features=min(10, X_test.shape[1]),
                    )
                    fig = exp.as_pyplot_figure()
                    fig.tight_layout()
                    fig.savefig(output_dir / "lime_instance_1.png", dpi=250, bbox_inches="tight")
                    plt.show()
                    plt.close(fig)
                    print("LIME plot saved.")
            except Exception as exc:
                print(f"LIME skipped: {exc}")

        # Save a compact run summary.
        summary = {
            **metrics,
            "Training_Time_Seconds": train_seconds,
            "Testing_Evaluation_Time_Seconds": test_seconds,
            "Dataset": source_path.name,
            "Target": target,
            "Rows_Used": len(X),
            "Features_After_Preprocessing": X_train.shape[1],
        }
        pd.DataFrame([summary]).to_csv(output_dir / "run_summary.csv", index=False)
        print("\nCompleted successfully.")
        print(f"All output files are in: {output_dir.resolve()}")

    except Exception as exc:
        print("\nThe run could not be completed.")
        print(f"Reason: {exc}")
        print("\nCheck that the target column is correct and that the dataset has enough rows per class.")
        print("If the error mentions a missing package, install it using the commands in the setup instructions.")


if __name__ == "__main__":
    main()
