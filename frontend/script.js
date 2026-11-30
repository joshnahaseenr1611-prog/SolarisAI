
let fluxChart = null;

function updateCurrentClock() {
  const clock = document.querySelector("[data-current-clock]");
  if (!clock) return;

  clock.textContent = new Date().toLocaleTimeString("en-IN", {
    timeZone: "Asia/Kolkata",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: true
  }) + " IST";
}

updateCurrentClock();
setInterval(updateCurrentClock, 1000);

function formatFlux(value) {
  const number = Number(value);
  return Number.isFinite(number) ? number.toExponential(2) : "--";
}

// Convert UTC observation timestamp to India Standard Time
function formatTime(value) {
  if (!value) return "--";

  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "--";

  return date.toLocaleString("en-IN", {
    timeZone: "Asia/Kolkata",
    day: "2-digit",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
    hour12: true
  }) + " IST";
}

function setText(selector, text) {
  document.querySelectorAll(selector).forEach(element => {
    element.textContent = text;
  });
}

function updateChart(history) {
  const canvas = document.querySelector("[data-flux-chart]");

  if (
    !canvas ||
    !Array.from(document.scripts).some(script =>
      script.src.toLowerCase().includes("chart.js")
    ) ||
    typeof Chart === "undefined"
  ) {
    return;
  }

  const records = Array.isArray(history) ? history : [];

  // Chart time labels converted from UTC to IST
  const labels = records.map(item => {
    const date = new Date(item.observation_time_utc);

    if (Number.isNaN(date.getTime())) return "--";

    return date.toLocaleTimeString("en-IN", {
      timeZone: "Asia/Kolkata",
      hour: "2-digit",
      minute: "2-digit",
      hour12: false
    });
  });

  const values = records.map(item => Number(item.xrsb_flux));

  const config = {
    type: "line",
    data: {
      labels,
      datasets: [{
        label: "GOES-18 XRS-B Flux",
        data: values,
        borderColor: "#ffad54",
        backgroundColor: "rgba(255,158,74,.10)",
        borderWidth: 1.8,
        pointRadius: records.length > 30 ? 1 : 3,
        pointHoverRadius: 5,
        pointBackgroundColor: "#ffd38a",
        tension: 0.32,
        fill: true
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: {
        intersect: false,
        mode: "index"
      },
      plugins: {
        legend: {
          display: false
        },
        tooltip: {
          backgroundColor: "#101d2d",
          borderColor: "rgba(255,190,106,.25)",
          borderWidth: 1,
          titleColor: "#dce9f5",
          bodyColor: "#ffbd70"
        }
      },
      scales: {
        x: {
          ticks: {
            color: "#7e91a6",
            maxTicksLimit: 8,
            maxRotation: 0
          },
          grid: {
            color: "rgba(150,185,215,.07)",
            drawBorder: false
          },
          title: {
            display: true,
            text: "TIME (IST)",
            color: "#73869a",
            font: {
              size: 9
            }
          }
        },
        y: {
          type: "logarithmic",
          ticks: {
            color: "#7e91a6",
            callback: value => value.toExponential(0)
          },
          grid: {
            color: "rgba(150,185,215,.07)",
            drawBorder: false
          },
          title: {
            display: true,
            text: "X-RAY FLUX (W/m²)",
            color: "#73869a",
            font: {
              size: 9
            }
          }
        }
      }
    }
  };

  if (fluxChart) {
    fluxChart.data = config.data;
    fluxChart.options = config.options;
    fluxChart.update();
  } else {
    fluxChart = new Chart(canvas, config);
  }
}

function updateHistoryTable(history) {
  const table = document.querySelector("[data-history-table]");
  if (!table) return;

  const records = Array.isArray(history)
    ? [...history].reverse().slice(0, 30)
    : [];

  setText(
    "[data-history-count]",
    `${records.length} RECORD${records.length === 1 ? "" : "S"}`
  );

  if (!records.length) {
    table.innerHTML =
      '<tr><td colspan="4" class="empty-row">No prediction history available.</td></tr>';
    return;
  }

  table.innerHTML = records.map(item => {
    const alert = Number(item.prediction) === 1;

    return `<tr>
      <td>${formatTime(item.observation_time_utc)}</td>
      <td>${formatFlux(item.xrsb_flux)}</td>
      <td>${(Number(item.flare_probability) * 100).toFixed(2)}%</td>
      <td><span class="status-pill ${alert ? "alert" : "no-alert"}">${alert ? "ALERT" : "NO ALERT"}</span></td>
    </tr>`;
  }).join("");
}

async function loadLiveData() {
  try {
    const response = await fetch("/api/live");
    const data = await response.json();

    if (!response.ok || !data.available || !data.latest) {
      throw new Error(data.message || "Prediction data unavailable.");
    }

    const latest = data.latest;
    const probability = Number(latest.flare_probability) * 100;
    const alert = Number(latest.prediction) === 1;

    const status = data.stale
      ? "STALE DATA"
      : (alert ? "ALERT" : "NO ALERT");

    setText("[data-probability]", `${probability.toFixed(2)}%`);
    setText("[data-flux]", formatFlux(latest.xrsb_flux));
    setText("[data-status]", status);

    setText(
      "[data-threshold]",
      `Model threshold: ${Number(latest.threshold).toFixed(2)}`
    );

    setText(
      "[data-time]",
      data.stale
        ? `Stale • ${data.data_age_minutes} min old`
        : `Updated • ${data.data_age_minutes} min ago`
    );

    // Latest observation time shown in IST
    setText(
      "[data-observation]",
      formatTime(latest.observation_time_utc)
    );

    setText(
      "[data-freshness]",
      data.stale
        ? `STALE • ${data.data_age_minutes} min old`
        : `FRESH • ${data.data_age_minutes} min ago`
    );

    updateChart(data.history);
    updateHistoryTable(data.history);

  } catch (error) {
    console.error("Solaris AI API error:", error);

    setText("[data-status]", "API ERROR");
    setText("[data-probability]", "--");
    setText("[data-flux]", "--");
    setText("[data-time]", "Backend unavailable");
  }
}

async function refreshPrediction(button) {
  const message = document.querySelector("[data-refresh-message]");

  button.disabled = true;

  const label = button.querySelector("span");

  if (label) {
    label.textContent = "Updating...";
  }

  if (message) {
    message.textContent =
      "Fetching latest GOES-18 data and generating a prediction...";
  }

  try {
    const response = await fetch("/api/refresh", {
      method: "POST"
    });

    const result = await response.json();

    if (!response.ok || !result.success) {
      throw new Error(result.message || "Prediction update failed.");
    }

    await loadLiveData();

    if (message) {
      message.textContent = "Prediction updated successfully.";
    }

  } catch (error) {
    if (message) {
      message.textContent = `Refresh failed: ${error.message}`;
    }

  } finally {
    button.disabled = false;

    if (label) {
      label.textContent = "Refresh Prediction";
    }
  }
}

document.querySelectorAll("[data-refresh]").forEach(button => {
  button.addEventListener("click", () => refreshPrediction(button));
});

// Load live prediction immediately
loadLiveData();

// Automatically reload prediction data every 60 seconds
setInterval(loadLiveData, 60000);
