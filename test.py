import os
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

MODEL_FOLDER = "saved_models"


def test_model(model_id):

    model_path = os.path.join(
        MODEL_FOLDER,
        model_id + ".joblib"
    )

    if not os.path.exists(model_path):
        raise FileNotFoundError("Trained model not found.")

    model_data = joblib.load(model_path)

    pipeline = model_data["pipeline"]

    X_test = model_data["X_test"]
    y_test = model_data["y_test"]

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    labels = pipeline.classes_

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    report = classification_report(
        y_test,
        predictions,
        zero_division=0,
        output_dict=True
    )

    return {
        "success": True,
        "tested_records": len(X_test),

        "metrics": {
            "accuracy": round(accuracy * 100, 2),
            "precision": round(precision * 100, 2),
            "recall": round(recall * 100, 2),
            "f1_score": round(f1 * 100, 2)
        },

        "confusion_matrix": matrix.tolist(),

        "confusion_labels": [
            str(item) for item in labels.tolist()
        ],

        "classification_report": report
    }