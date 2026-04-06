// static/script.js

let myChart; // Stores the chart instance to allow updates

/**
 * Renders the Price Trend Chart using Chart.js
 */
function renderChart(labels, dataPoints) {
  const ctx = document.getElementById("predictionChart").getContext("2d");
  if (myChart) myChart.destroy(); // Prevent overlapping charts

  myChart = new Chart(ctx, {
    type: "line",
    data: {
      labels: labels,
      datasets: [
        {
          label: "Price Trend ($)",
          data: dataPoints,
          borderColor: "#3b82f6",
          backgroundColor: "rgba(59, 130, 246, 0.1)",
          fill: true,
          tension: 0.4,
        },
      ],
    },
    options: { responsive: true, scales: { y: { beginAtZero: false } } },
  });
}

/**
 * Handles the Prediction Trigger
 */
document.getElementById("predictBtn").addEventListener("click", function () {
  const ticker =
    document.getElementById("tickerInput").value.toUpperCase() || "AAPL";
  const loader = document.getElementById("loader");
  const resultArea = document.getElementById("result-area");

  loader.style.display = "block";
  resultArea.style.display = "none";

  fetch("/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ticker: ticker }),
  })
    .then((res) => res.json())
    .then((data) => {
      loader.style.display = "none";
      if (data.error) {
        alert(data.error);
        return;
      }

      // Update Textual Metrics
      document.getElementById("displayTicker").innerText =
        `${data.ticker} Intelligence`;
      document.getElementById("current-price").innerText =
        `$${data.current_price}`;
      document.getElementById("predicted-price").innerText =
        `$${data.predicted_price}`;
      document.getElementById("sentiment-val").innerText = data.sentiment_score;
      document.getElementById("accuracy-val").innerText = data.accuracy;

      document.getElementById("base-score-val").innerText = data.base_score;
      document.getElementById("final-score-val").innerText = data.final_score;

      // Update Decision/Signal Styling
      const sig = document.getElementById("decision");
      sig.innerText = data.decision;
      sig.className = `decision-${data.decision}`;

      // Render dynamic trend chart
      renderChart(data.chart_labels, data.chart_data);
      resultArea.style.display = "block";

      //       // --- ADD FROM HERE ---
      //       document.getElementById("displayTicker").innerText = `${data.ticker} Intelligence`;
      //       document.getElementById("current-price").innerText = `$${data.current_price}`;
      //       document.getElementById("predicted-price").innerText = `$${data.predicted_price}`;

      //       // Update the 3 key values
      //       document.getElementById("base-score-val").innerText = data.base_score;
      //       document.getElementById("sentiment-val").innerText = data.sentiment_score;
      //       document.getElementById("final-score-val").innerText = data.final_score;

      //       document.getElementById("accuracy-val").innerText = data.accuracy;

      //       const sig = document.getElementById("decision");
      //       sig.innerText = data.decision;
      //       sig.className = `decision-${data.decision}`;
      // // --- TO HERE ---
    })
    .catch((err) => {
      loader.style.display = "none";
      console.error("Prediction failed:", err);
    });
});

/**
 * Periodically refreshes the live market watchlist
 */
function updateWatchlist() {
  fetch("/watchlist")
    .then((res) => res.json())
    .then((data) => {
      const container = document.getElementById("watchlist-container");
      container.innerHTML = ""; // Clear existing entries
      data.forEach((item) => {
        container.innerHTML += `
                    <div class="list-item">
                        <div class="stock-ticker">${item.ticker}</div>
                        <div style="text-align:right">
                            <div class="stock-price">$${item.price}</div>
                            <div class="stock-change-${item.status}">${item.change}</div>
                        </div>
                    </div>`;
      });
    })
    .catch((err) => console.error("Watchlist refresh failed:", err));
}

// Initializing real-time features
updateWatchlist();
setInterval(updateWatchlist, 60000); // Polling every 60 seconds
