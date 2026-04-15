"""
Module 5 Week A — Integration: ML Evaluation Pipeline

Build a structured evaluation pipeline that compares 5 model
configurations using cross-validation with ColumnTransformer + Pipeline.
"""



import pandas as pd
import numpy as np
from sklearn.model_selection import cross_validate, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.dummy import DummyClassifier


NUMERIC_FEATURES = ["tenure", "monthly_charges", "total_charges",
                    "num_support_calls", "senior_citizen",
                    "has_partner", "has_dependents"]

CATEGORICAL_FEATURES = ["gender", "contract_type", "internet_service",
                        "payment_method"]


def load_and_prepare(filepath="data/telecom_churn.csv"):
    """Load data and separate features from target.

    Returns:
        Tuple of (X, y) where X is a DataFrame of features
        and y is a Series of the target (churned).
    """
    df = pd.read_csv(filepath)

    target_col = "churned"

    df = df.drop(columns=["customer_id"])
    if df[target_col].dtype == "object":
        df[target_col] = df[target_col].map({"No": 0, "Yes": 1})
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    expected_features = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    missing = [col for col in expected_features if col not in df.columns]

    if missing:
      print(f"Warning: The following expected features are missing from the data: {missing}")
      return None

    X = df[expected_features]
    y = df[target_col]


   
    return X, y



def build_preprocessor():
    """Build a ColumnTransformer for numeric and categorical features.

    Returns:
        ColumnTransformer that scales numeric features and
        one-hot encodes categorical features.
    """
    OneHotEncoder(drop='first', handle_unknown='ignore' )

    
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(drop='first', handle_unknown='ignore'), CATEGORICAL_FEATURES)
        ]
    )
    return preprocessor

def define_models():
    """Define the 5 model configurations to compare.

    Two dummy baselines are included to teach two different lessons:
    most_frequent demonstrates the accuracy inflation problem on imbalanced
    data; stratified shows what random guessing in proportion to class
    frequencies looks like, so F1 carries meaningful signal when comparing.

    Returns:
        Dictionary mapping model name to (preprocessor, model) Pipeline.
    """
   
    preprocessor = build_preprocessor()

    models = {
        "dummy_most_frequent": Pipeline([
            ("preprocessor", preprocessor),
            ("model", DummyClassifier(strategy="most_frequent"))
        ]),
        "dummy_stratified": Pipeline([
            ("preprocessor", preprocessor),
            ("model", DummyClassifier(strategy="stratified", random_state=42))
        ]),
        "logistic_regression": Pipeline([
            ("preprocessor", preprocessor),
            ("model", LogisticRegression(random_state=42, max_iter=1000 , class_weight='balanced' ,solver='lbfgs'))
        ]),
        "ridge_classifier": Pipeline([
            ("preprocessor", preprocessor),
            ("model", RidgeClassifier(random_state=42, class_weight='balanced'))
        ]),
        "logReg_L1": Pipeline([
            ("preprocessor", preprocessor),
            ("model", LogisticRegression(C=0.1, l1_ratio=1, solver='saga', random_state=42 , max_iter=1000 , class_weight='balanced'))
        ])
    }
    return models



def evaluate_models(models, X, y, cv=5, random_state=42):
    """Run cross-validation on all models and return results.

    Args:
        models: Dictionary of {name: Pipeline}.
        X: Feature DataFrame.
        y: Target Series.
        cv: Number of folds.
        random_state: Random seed.

    Returns:
        DataFrame with columns: model, accuracy_mean, accuracy_std,
        precision_mean, recall_mean, f1_mean.
    """
    cv_results = []
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)

    for name, pipeline in models.items():
        scores = cross_validate(pipeline, X, y, cv=skf,
                                scoring=["accuracy", "precision", "recall", "f1"],
                                return_train_score=False)
        cv_results.append({
            "model": name,
            "accuracy_mean": scores["test_accuracy"].mean(),
            "accuracy_std": scores["test_accuracy"].std(),
            "precision_mean": scores["test_precision"].mean(),
            "recall_mean": scores["test_recall"].mean(),
            "f1_mean": scores["test_f1"].mean()
        })

    results_df = pd.DataFrame(cv_results)
    return results_df


from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score

def evaluate_models(models, X, y, cv=5, random_state=42):
    cv_results = []
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)

    # Custom scoring to avoid warnings
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
    }

    for name, pipeline in models.items():
        scores = cross_validate(
            pipeline,
            X,
            y,
            cv=skf,
            scoring=scoring,
            return_train_score=False
        )

        cv_results.append({
            "model": name,
            "accuracy_mean": scores["test_accuracy"].mean(),
            "accuracy_std": scores["test_accuracy"].std(),
            "precision_mean": scores["test_precision"].mean(),
            "recall_mean": scores["test_recall"].mean(),
            "f1_mean": scores["test_f1"].mean(),
        })

    results_df = pd.DataFrame(cv_results).sort_values(by="f1_mean", ascending=False)
    return results_df

def recommend_model(results_df):
    """Print a recommendation based on the results.

    Args:
        results_df: DataFrame from evaluate_models.
    """
    print("\n=== Model Comparison Table (CV results) ===")
    print(results_df.to_string(index=False))
    print("\n=== Recommendation ===")
    print("Write your recommendation in the PR description.")


def final_evaluation(pipeline, X_train, X_test, y_train, y_test):
    """Train a pipeline on full training data and evaluate on the held-out test set."""
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0)
    }
    return metrics


if __name__ == "__main__":
    data = load_and_prepare()
    if data is not None:
        X, y = data
        print(f"Data: {X.shape[0]} rows, {X.shape[1]} features")
        print(f"Churn rate: {y.mean():.2%}")

        # Create 80/20 train/test split. The test set is held out for the
        # final evaluation in Task 5 — do not use it during cross-validation.
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        print(f"Train: {X_train.shape[0]} rows | Test: {X_test.shape[0]} rows")

        models = define_models()
        if models:
            # Task 4: cross-validation on training data only
            results = evaluate_models(models, X_train, y_train)
            if results is not None:
                recommend_model(results)

                # Task 5: final evaluation on the held-out test set.
                # Select the best model based on highest F1 score among non-dummy models
                non_dummy_results = results[
                    ~results["model"].str.contains("dummy", case=False)
                ].copy()

                best_model_name = non_dummy_results.sort_values(
                    by="f1_mean", ascending=False
                ).iloc[0]["model"]

                best_pipeline = models[best_model_name]
                test_metrics = final_evaluation(
                    best_pipeline, X_train, X_test, y_train, y_test
                )

                print("\n=== Final Evaluation on Held-Out Test Set ===")
                print(f"Best model selected from CV: {best_model_name}")

                cv_row = results[results["model"] == best_model_name].iloc[0]
                print("\nCV estimates vs Test metrics:")
                print(f"CV accuracy_mean:  {cv_row['accuracy_mean']:.4f} | Test accuracy:  {test_metrics['accuracy']:.4f}")
                print(f"CV precision_mean: {cv_row['precision_mean']:.4f} | Test precision: {test_metrics['precision']:.4f}")
                print(f"CV recall_mean:    {cv_row['recall_mean']:.4f} | Test recall:    {test_metrics['recall']:.4f}")
                print(f"CV f1_mean:        {cv_row['f1_mean']:.4f} | Test f1:        {test_metrics['f1']:.4f}")