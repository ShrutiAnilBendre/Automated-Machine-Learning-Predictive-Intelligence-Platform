
document.addEventListener("DOMContentLoaded", function () {

    const fileInput = document.getElementById("csvFile");
    const fileName = document.getElementById("fileName");
    const uploadForm = document.getElementById("uploadForm");
    const uploadBtn = document.getElementById("uploadBtn");
    const dropArea = document.getElementById("dropArea");
    const trainingForm = document.getElementById("trainingForm");
    const trainBtn = document.getElementById("trainBtn");

    if (fileInput) {

        fileInput.addEventListener("change", function () {

            if (!this.files.length) {
                fileName.textContent = "No file selected";
                return;
            }

            const file = this.files[0];

            if (!file.name.toLowerCase().endsWith(".csv")) {
                alert("Please select a CSV file.");
                this.value = "";
                fileName.textContent = "No file selected";
                return;
            }

            if (file.size > 20 * 1024 * 1024) {
                alert("Maximum file size is 20 MB.");
                this.value = "";
                fileName.textContent = "No file selected";
                return;
            }

            fileName.innerHTML =
                '<i class="fa-solid fa-file-circle-check me-2"></i>' +
                file.name;
        });
    }

    if (dropArea && fileInput) {

        ["dragenter", "dragover"].forEach(function (eventName) {
            dropArea.addEventListener(eventName, function (event) {
                event.preventDefault();
                dropArea.classList.add("dragover");
            });
        });

        ["dragleave", "drop"].forEach(function (eventName) {
            dropArea.addEventListener(eventName, function (event) {
                event.preventDefault();
                dropArea.classList.remove("dragover");
            });
        });

        dropArea.addEventListener("drop", function (event) {

            const files = event.dataTransfer.files;

            if (!files.length) return;

            const file = files[0];

            if (!file.name.toLowerCase().endsWith(".csv")) {
                alert("Only CSV files are supported.");
                return;
            }

            fileInput.files = files;
            fileInput.dispatchEvent(new Event("change"));
        });
    }

    if (uploadForm) {

        uploadForm.addEventListener("submit", function () {

            if (uploadBtn) {
                uploadBtn.disabled = true;
                uploadBtn.innerHTML =
                    '<i class="fa-solid fa-spinner fa-spin me-2"></i>Uploading...';
            }
        });
    }

    if (trainingForm) {

        trainingForm.addEventListener("submit", function () {

            if (trainBtn) {
                trainBtn.disabled = true;
                trainBtn.innerHTML =
                    '<i class="fa-solid fa-spinner fa-spin me-2"></i>Training Models...';
            }
        });
    }

});
