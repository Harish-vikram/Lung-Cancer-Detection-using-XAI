document.getElementById("uploadForm").addEventListener("submit", function (e) {
    e.preventDefault();  // Prevent form from reloading the page

    let fileInput = document.getElementById("fileInput").files[0];
    if (!fileInput) {
        alert("Please select a file before uploading.");
        return;
    }

    let formData = new FormData();
    formData.append("file", fileInput);

    let progressBar = document.getElementById("progressBar");
    progressBar.style.width = "0%";
    document.getElementById("page1").style.display = "none";  // Hide Page 1
    document.getElementById("page2").style.display = "none";  // Hide Page 2

    // Start polling for progress updates
    let progressInterval = setInterval(() => {
        fetch("/progress")
            .then(response => response.json())
            .then(data => {
                progressBar.style.width = data.progress + "%";
                if (data.progress >= 100) {
                    clearInterval(progressInterval);  // Stop polling when progress reaches 100%
                }
            });
    }, 500);  // Poll every 500ms

    fetch("/upload", { method: "POST", body: formData })
        .then(response => response.json())
        .then(data => {
            clearInterval(progressInterval);  // Stop polling
            progressBar.style.width = "100%";

            if (data.error) {
                alert("Error: " + data.error);
                return;
            }

            // Display the predicted class label
            document.getElementById("predictedClassLabel").innerText = "Predicted Class: " + data.predicted_class;
            document.getElementById("classLabel").innerText = data.predicted_class; // <<< Fix: update the span inside page1

            // Display the processed images
            document.getElementById("originalImageWithLabel").src = "/download/original_with_label.png";
            document.getElementById("limeImage").src = "/download/lime.png";
            document.getElementById("gradcamImage").src = "/download/gradcam.png";
            document.getElementById("limeBarChart").src = "/download/lime_bar_chart.png";

            // Set download links
            document.getElementById("downloadOriginalWithLabel").href = "/download/original_with_label.png";
            document.getElementById("downloadLIME").href = "/download/lime.png";
            document.getElementById("downloadGradCAM").href = "/download/gradcam.png";
            document.getElementById("downloadLIMEBarChart").href = "/download/lime_bar_chart.png";

            // Show Page 1 after processing
            showPage1();
        })
        .catch(error => {
            alert("Upload failed! Check the backend logs.");
            console.error("Error:", error);
        });
});

// Function to show Page 1
function showPage1() {
    document.getElementById("page1").style.display = "block";
    document.getElementById("page2").style.display = "none";
}

// Function to show Page 2
function showPage2() {
    document.getElementById("page1").style.display = "none";
    document.getElementById("page2").style.display = "block";
}
