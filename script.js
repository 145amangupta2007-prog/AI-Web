
async function checkNews() {

    const news = document.getElementById("news").value.trim();
    const language = document.getElementById("language").value;

    const button = document.getElementById("checkBtn");
    const message = document.getElementById("message");
    const result = document.getElementById("result");

    if (news.length < 20) {
        message.innerText = "Please enter at least 20 characters.";
        return;
    }

    button.disabled = true;
    button.innerText = "Analyzing...";
    message.innerText = "AI is analyzing your news...";
    result.classList.add("hidden");

    try {

        const response = await fetch(
            "https://ai-web-backend-qxoc.onrender.com/predict",
            {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({
                    news: news,
                    language: language
                })
            }
        );

        if (!response.ok) {
            throw new Error("Server error");
        }

        const data = await response.json();

        document.getElementById("prediction").innerText =
            data.label;

        document.getElementById("confidence").innerText =
            "Confidence: " + data.confidence + "%";

        document.getElementById("details").innerText =
            data.message || "AI prediction is not final proof.";

        result.classList.remove("hidden");
        message.innerText = "";

    } catch (error) {

        message.innerText =
            "Backend is not connected yet. We will connect it soon.";

    } finally {

        button.disabled = false;
        button.innerText = "🔍 Check News";

    }
}
