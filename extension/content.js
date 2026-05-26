// Get all reviews if needed
function getAmazonReviews() {

    let reviewElements = document.querySelectorAll('[data-hook="review-body"], .review-text-content span');

    let reviews = [];

    reviewElements.forEach(el => {

        let text = el.innerText.trim();

        if (text.length > 0) {
            reviews.push(text);
        }

    });

    console.log("Reviews detected:", reviews);

    return reviews;
}


// Capture selected text from the page
document.addEventListener("mouseup", () => {

    const selectedText = window.getSelection().toString().trim();

    if (selectedText.length > 3) {

        console.log("Selected Review:", selectedText);

        chrome.storage.local.set({
            selectedReview: selectedText
        });

    }

});


// Popup message listener
chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {

    if (request.action === "getReviews") {

        let reviews = getAmazonReviews();

        sendResponse({ reviews: reviews });

    }

});