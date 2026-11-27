let datasetId = null;
let trainedModelId = null;
let featureColumns = [];


// =====================================
// UPLOAD DATASET
// =====================================

async function uploadDataset() {

    const fileInput = document.getElementById("datasetFile");

    if (!fileInput.files.length) {
        alert("Please select a CSV dataset.");
        return;
    }

    const formData = new FormData();

    formData.append("file", fileInput.files[0]);

    document.getElementById("uploadStatus").innerText =
        "Uploading dataset...";

    try {

        const response = await fetch("/api/upload", {
            method: "POST",
            body: formData
        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.error);
        }

        datasetId = result.dataset_id;

        trainedModelId = null;

        document.getElementById("uploadStatus").innerText =
            "Dataset uploaded successfully!";

        document.getElementById("totalRows").innerText =
            result.rows;

        document.getElementById("totalColumns").innerText =
            result.columns.length;

        document.getElementById("missingValues").innerText =
            result.missing_values;

        document.getElementById("duplicateRows").innerText =
            result.duplicates;

        const select = document.getElementById("targetColumn");

        select.innerHTML =
            '<option value="">Select target column</option>';

        result.columns.forEach(column => {

            const option = document.createElement("option");

            option.value = column;
            option.textContent = column;

            select.appendChild(option);

        });

        displayPreview(result.columns, result.preview);

        resetResults();

    } catch (error) {

        document.getElementById("uploadStatus").innerText =
            "Upload Error: " + error.message;

    }

}


// =====================================
// DATASET PREVIEW
// =====================================

function displayPreview(columns, rows) {

    const table = document.getElementById("previewTable");

    const thead = table.querySelector("thead");
    const tbody = table.querySelector("tbody");

    thead.innerHTML = "";
    tbody.innerHTML = "";

    const header = document.createElement("tr");

    columns.forEach(column => {

        const th = document.createElement("th");

        th.textContent = column;

        header.appendChild(th);

    });

    thead.appendChild(header);

    rows.forEach(row => {

        const tr = document.createElement("tr");

        columns.forEach(column => {

            const td = document.createElement("td");

            td.textContent = row[column] ?? "";

            tr.appendChild(td);

        });

        tbody.appendChild(tr);

    });

}


// =====================================
// TRAIN MODEL
// =====================================

async function trainModel() {

    if (!datasetId) {
        alert("Upload dataset first.");
        return;
    }

    const target = document.getElementById("targetColumn").value;

    if (!target) {
        alert("Select target column.");
        return;
    }

    const button = document.getElementById("trainButton");

    button.disabled = true;
    button.innerText = "Training...";

    document.getElementById("testButton").disabled = true;

    trainedModelId = null;
    featureColumns = [];

    document.getElementById("trainStatus").innerText =
        "Training algorithms...";

    try {

        const response = await fetch("/api/train", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                dataset_id: datasetId,
                target: target
            })

        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.error);
        }

        trainedModelId = result.model_id;
        featureColumns = result.features;

        document.getElementById("trainRows").innerText =
            result.train_rows;

        document.getElementById("bestModel").innerText =
            result.best_model;

        document.getElementById("cvScore").innerText =
            result.best_cv_f1 + "%";

        displayComparison(result.comparison, result.best_model);

        document.getElementById("trainStatus").innerText =
            "Training completed successfully!";

        document.getElementById("testButton").disabled = false;

        createPredictionForm(featureColumns);

    } catch (error) {

        document.getElementById("trainStatus").innerText =
            "Training Error: " + error.message;

    } finally {

        button.disabled = false;
        button.innerText = "Train Model";

    }

}


// =====================================
// ALGORITHM COMPARISON
// =====================================

function displayComparison(results, bestModel) {

    const table = document.getElementById("comparisonTable");

    table.innerHTML = "";

    results.forEach(item => {

        const row = document.createElement("tr");

        const name = document.createElement("td");
        name.textContent = item.model;

        const score = document.createElement("td");

        score.textContent =
            item.cv_f1 === null ? "Failed" : item.cv_f1 + "%";

        const status = document.createElement("td");

        status.textContent =
            item.model === bestModel
                ? "Best Model Selected"
                : item.status;

        row.append(name, score, status);

        table.appendChild(row);

    });

}


// =====================================
// TEST MODEL
// =====================================

async function testModel() {

    if (!trainedModelId) {
        alert("Train a model first.");
        return;
    }

    const button = document.getElementById("testButton");

    button.disabled = true;
    button.innerText = "Testing...";

    document.getElementById("testStatus").innerText =
        "Testing model...";

    try {

        const response = await fetch("/api/test", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                model_id: trainedModelId
            })

        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.error);
        }

        document.getElementById("testRows").innerText =
            result.tested_records;

        document.getElementById("accuracy").innerText =
            result.metrics.accuracy + "%";

        document.getElementById("precision").innerText =
            result.metrics.precision + "%";

        document.getElementById("recall").innerText =
            result.metrics.recall + "%";

        document.getElementById("f1Score").innerText =
            result.metrics.f1_score + "%";

        displayConfusionMatrix(
            result.confusion_matrix,
            result.confusion_labels
        );

        document.getElementById("testStatus").innerText =
            "Testing completed successfully!";

    } catch (error) {

        document.getElementById("testStatus").innerText =
            "Testing Error: " + error.message;

    } finally {

        button.disabled = false;
        button.innerText = "Test Model";

    }

}


// =====================================
// CONFUSION MATRIX
// =====================================

function displayConfusionMatrix(matrix, labels) {

    const table = document.getElementById("confusionTable");

    table.innerHTML = "";

    const header = document.createElement("tr");

    const first = document.createElement("th");

    first.textContent = "Actual / Predicted";

    header.appendChild(first);

    labels.forEach(label => {

        const th = document.createElement("th");

        th.textContent = label;

        header.appendChild(th);

    });

    table.appendChild(header);

    matrix.forEach((values, index) => {

        const row = document.createElement("tr");

        const heading = document.createElement("th");

        heading.textContent = labels[index];

        row.appendChild(heading);

        values.forEach(value => {

            const td = document.createElement("td");

            td.textContent = value;

            row.appendChild(td);

        });

        table.appendChild(row);

    });

}


// =====================================
// DATABASE HISTORY
// =====================================

async function loadHistory() {

    const table = document.getElementById("historyTable");

    table.innerHTML =
        "<tr><td colspan='6'>Loading...</td></tr>";

    try {

        const response = await fetch("/api/history");

        const records = await response.json();

        if (!response.ok) {
            throw new Error(records.error);
        }

        table.innerHTML = "";

        if (records.length === 0) {

            table.innerHTML =
                "<tr><td colspan='6'>No history found.</td></tr>";

            return;

        }

        records.forEach(record => {

            const row = document.createElement("tr");

            const values = [

                record.filename,
                record.best_model,
                record.train_rows,
                record.test_rows,

                record.accuracy === null
                    ? "Not tested"
                    : record.accuracy + "%",

                record.status

            ];

            values.forEach(value => {

                const td = document.createElement("td");

                td.textContent = value ?? "-";

                row.appendChild(td);

            });

            table.appendChild(row);

        });

    } catch (error) {

        table.innerHTML =
            "<tr><td colspan='6'>" +
            error.message +
            "</td></tr>";

    }

}


// =====================================
// PREDICTION FORM
// =====================================

function createPredictionForm(columns) {

    const container = document.getElementById("predictionForm");

    container.innerHTML = "";

    columns.forEach((column, index) => {

        const wrapper = document.createElement("div");

        wrapper.className = "prediction-field";

        const label = document.createElement("label");

        label.textContent = column;

        const input = document.createElement("input");

        input.type = "text";

        input.placeholder = "Enter " + column;

        input.dataset.index = index;

        wrapper.append(label, input);

        container.appendChild(wrapper);

    });

}


// =====================================
// PREDICTION
// =====================================

async function makePrediction() {

    if (!trainedModelId) {
        alert("Train a model first.");
        return;
    }

    const inputs = document.querySelectorAll(
        "#predictionForm input"
    );

    const inputData = {};

    for (const input of inputs) {

        if (input.value.trim() === "") {

            alert("Fill all prediction fields.");

            input.focus();

            return;

        }

        const index = Number(input.dataset.index);

        inputData[featureColumns[index]] =
            input.value.trim();

    }

    try {

        const response = await fetch("/api/predict", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({

                model_id: trainedModelId,

                input_data: inputData

            })

        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.error);
        }

        document.getElementById("predictionResult").innerText =
            "Predicted Result: " + result.prediction;

    } catch (error) {

        document.getElementById("predictionResult").innerText =
            "Prediction Error: " + error.message;

    }

}


// =====================================
// RESET RESULTS
// =====================================

function resetResults() {

    trainedModelId = null;
    featureColumns = [];

    document.getElementById("trainRows").innerText = "0";
    document.getElementById("testRows").innerText = "0";

    document.getElementById("bestModel").innerText = "-";
    document.getElementById("cvScore").innerText = "-";

    document.getElementById("accuracy").innerText = "0%";
    document.getElementById("precision").innerText = "0%";
    document.getElementById("recall").innerText = "0%";
    document.getElementById("f1Score").innerText = "0%";

    document.getElementById("comparisonTable").innerHTML = "";
    document.getElementById("confusionTable").innerHTML = "";

    document.getElementById("trainStatus").innerText = "";
    document.getElementById("testStatus").innerText = "";

    document.getElementById("predictionForm").innerHTML =
        "<p>Train a model first.</p>";

    document.getElementById("predictionResult").innerText = "";

    document.getElementById("testButton").disabled = true;

}