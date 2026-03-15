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

chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {

    if (request.action === "getReviews") {

        let reviews = getAmazonReviews();

        sendResponse({ reviews: reviews });
    }

});