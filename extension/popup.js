const checkBtn = document.getElementById("checkBtn");
const clearBtn = document.getElementById("clearBtn");

const textarea = document.getElementById("reviewText");
const scoreText = document.getElementById("score");
const statusText = document.getElementById("status");


// Load selected review automatically when popup opens
document.addEventListener("DOMContentLoaded", () => {

    chrome.storage.local.get(["selectedReview"], (result) => {

        if (result.selectedReview) {
            textarea.value = result.selectedReview;
            statusText.innerText = "Review detected";
        } else {
            statusText.innerText = "Select a review on the page";
        }

    });

});


// CHECK REVIEW BUTTON
checkBtn.onclick = async () => {

    const review = textarea.value.trim();

    if (!review) {
        alert("Select a review on the page first");
        return;
    }

    statusText.innerText = "Analyzing...";
    scoreText.innerText = "...";

    try {

        const response = await fetch("http://127.0.0.1:5000/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ review })
        });

        const data = await response.json();

        scoreText.innerText = data.trust_score + "%";

        if (data.prediction === "Fake") {

            statusText.innerText = "⚠ Fake Review";
            document.querySelector(".circle").style.borderColor = "#ef4444";
            scoreText.style.color = "#ef4444";

        } else {

            statusText.innerText = "✅ Genuine Review";
            document.querySelector(".circle").style.borderColor = "#10b981";
            scoreText.style.color = "#10b981";

        }

    } catch (err) {

        console.error(err);
        statusText.innerText = "Server error";

    }

};


// CLEAR BUTTON
clearBtn.onclick = () => {

    textarea.value = "";
    scoreText.innerText = "--%";
    statusText.innerText = "Waiting for review";

    chrome.storage.local.remove("selectedReview");

};