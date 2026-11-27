import os
import uuid
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold, cross_val_score

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier
)

from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC


MODEL_FOLDER = "saved_models"

os.makedirs(MODEL_FOLDER, exist_ok=True)


def train_model(df, target):

    if target not in df.columns:
        raise ValueError("Target column not found.")

    df = df.drop_duplicates().copy()
    df = df.dropna(subset=[target])

    if len(df) < 10:
        raise ValueError("Dataset must contain at least 10 records.")

    X = df.drop(columns=[target])
    y = df[target]

    if X.shape[1] == 0:
        raise ValueError("No feature columns available.")

    if y.nunique() < 2:
        raise ValueError("Target must contain at least two classes.")

    if y.nunique() > 20:
        raise ValueError("Maximum 20 target classes supported.")

    numeric_columns = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = [
        col for col in X.columns
        if col not in numeric_columns
    ]

    for col in numeric_columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    if y.value_counts().min() < 2:
        raise ValueError("Each target class needs at least 2 records.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    folds = min(3, int(y_train.value_counts().min()))

    if folds < 2:
        raise ValueError("Insufficient training records for cross-validation.")

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    transformers = []

    if numeric_columns:
        transformers.append(
            ("numeric", numeric_pipeline, numeric_columns)
        )

    if categorical_columns:
        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    preprocessor = ColumnTransformer(
        transformers=transformers
    )

    algorithms = {

        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced"
        ),

        "Decision Tree": DecisionTreeClassifier(
            random_state=42,
            class_weight="balanced"
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            random_state=42,
            class_weight="balanced"
        ),

        "Extra Trees": ExtraTreesClassifier(
            n_estimators=150,
            random_state=42,
            class_weight="balanced"
        ),

        "Gradient Boosting": GradientBoostingClassifier(
            random_state=42
        ),

        "K-Nearest Neighbors": KNeighborsClassifier(
            n_neighbors=5
        ),

        "Support Vector Machine": SVC(
            class_weight="balanced"
        )

    }

    cv = StratifiedKFold(
        n_splits=folds,
        shuffle=True,
        random_state=42
    )

    comparison = []

    best_score = -1
    best_model = None
    best_model_name = None

    for name, algorithm in algorithms.items():

        pipeline = Pipeline([
            ("preprocessing", preprocessor),
            ("model", algorithm)
        ])

        try:

            scores = cross_val_score(
                pipeline,
                X_train,
                y_train,
                cv=cv,
                scoring="f1_weighted",
                error_score="raise"
            )

            mean_score = float(np.mean(scores))

            comparison.append({
                "model": name,
                "cv_f1": round(mean_score * 100, 2),
                "status": "Success"
            })

            if mean_score > best_score:

                best_score = mean_score
                best_model = pipeline
                best_model_name = name

        except Exception as error:

            comparison.append({
                "model": name,
                "cv_f1": None,
                "status": "Failed: " + str(error)[:150]
            })

    if best_model is None:
        raise ValueError("All algorithms failed.")

    best_model.fit(X_train, y_train)

    model_id = str(uuid.uuid4())

    model_data = {

        "pipeline": best_model,
        "feature_columns": X.columns.tolist(),
        "numeric_columns": numeric_columns,
        "target": target,
        "best_model": best_model_name,
        "X_test": X_test,
        "y_test": y_test

    }

    joblib.dump(
        model_data,
        os.path.join(MODEL_FOLDER, model_id + ".joblib")
    )

    return {

        "success": True,
        "model_id": model_id,
        "best_model": best_model_name,
        "best_cv_f1": round(best_score * 100, 2),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "total_rows": len(df),
        "features": X.columns.tolist(),
        "comparison": comparison

    }