document.getElementById("scan").addEventListener("click", async () => {

    document.getElementById("result").innerText = "Checking selected text...";

    let [tab] = await chrome.tabs.query({ active: true, currentWindow: true });

    let results = await chrome.scripting.executeScript({
        target: { tabId: tab.id },
        func: () => window.getSelection().toString()
    });

    let selectedText = results[0].result;

    if (!selectedText || selectedText.length < 5) {
        document.getElementById("result").innerText = "Please select a review first.";
        return;
    }

    let response = await fetch("http://127.0.0.1:5000/predict", {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify({ review: selectedText })
    });

    let data = await response.json();

    document.getElementById("result").innerText =
        "Prediction: " + data.prediction +
        "\nFake Probability: " + data.fake_probability + "%" +
        "\nTrust Score: " + data.trust_score + "%";

});