const flareStageLabels = [
  "QUIET / BACKGROUND",
  "PRE-FLARE / POSSIBLE RISE",
  "RISING PHASE",
  "PEAK PHASE",
  "DECAY PHASE",
  "RECOVERY PHASE",
  "RETURNED TO BACKGROUND",
  "UNKNOWN / INSUFFICIENT DATA"
];

const flareStageCodes = new Map(
  flareStageLabels.map((label, index) => [label, index])
);

let flareFluxChart = null;
let flareStageChart = null;

function phaseText(selector, value) {
  const element = document.querySelector(selector);
  if (element) element.textContent = value == null || value === "" ? "--" : value;
}

function formatUtc(value) {
  if (!value) return "Not observed";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "Not available";
  return date.toLocaleString("en-GB", {
    timeZone: "UTC",
    year: "numeric",
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false
  }) + " UTC";
}

function formatPhaseFlux(value) {
  const number = Number(value);
  return Number.isFinite(number) && number > 0
    ? `${number.toExponential(2)} W/m²`
    : "Not available";
}

function formatDuration(value) {
  const minutes = Number(value);
  if (!Number.isFinite(minutes) || minutes < 0) return "Not available";
  if (minutes < 60) return `${Math.round(minutes)} min`;
  const hours = Math.floor(minutes / 60);
  const remainder = Math.round(minutes % 60);
  return `${hours} h ${remainder} min`;
}

function escapePhaseHtml(value) {
  return String(value == null ? "" : value).replace(/[&<>"']/g, character => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;"
  })[character]);
}

async function getPhasePayload(url) {
  try {
    const response = await fetch(url);
    const payload = await response.json();
    return { payload, ok: response.ok };
  } catch (error) {
    return {
      ok: false,
      payload: {
        available: false,
        error: error instanceof Error ? error.message : "Request failed."
      }
    };
  }
}

function updatePhaseState(stage, recovery, live) {
  const state = document.querySelector("[data-flare-state]");
  const content = document.querySelector("[data-flare-content]");
  if (!state || !content) return;

  content.hidden = false;
  if (!stage.available || stage.data_status === "INSUFFICIENT_DATA") {
    state.textContent = stage.error || stage.stage_reason || "Current phase is unavailable.";
    state.classList.add("is-error");
  } else if (stage.stale || stage.data_status === "STALE") {
    state.textContent = "GOES-18 data is stale. The current phase is intentionally shown as unknown.";
    state.classList.add("is-error");
  } else {
    state.textContent = `Experimental estimates from ${formatUtc(stage.current_time_utc)}.`;
    state.classList.remove("is-error");
  }

  const currentStage = stage.current_stage || "UNKNOWN / INSUFFICIENT DATA";
  phaseText("[data-phase-stage]", currentStage);
  phaseText("[data-phase-reason]", stage.stage_reason || stage.error || "Current phase unavailable.");

  const dataAge = Number(stage.data_age_minutes);
  let freshness = "UNAVAILABLE";
  if (stage.stale || stage.data_status === "STALE") {
    freshness = Number.isFinite(dataAge) ? `STALE • ${dataAge.toFixed(1)} min old` : "STALE";
  } else if (stage.data_status === "FRESH") {
    freshness = Number.isFinite(dataAge) ? `FRESH • ${dataAge.toFixed(1)} min old` : "FRESH";
  } else if (stage.data_status === "INSUFFICIENT_DATA") {
    freshness = "INSUFFICIENT DATA";
  }
  phaseText("[data-phase-freshness]", freshness);
  phaseText("[data-phase-observation-time]", formatUtc(stage.current_time_utc));

  const liveData = live.payload || {};
  const latest = liveData.latest;
  const probability = latest ? Number(latest.flare_probability) : NaN;
  const modelAvailable = live.ok && liveData.available && latest && Number.isFinite(probability);
  phaseText(
    "[data-phase-model-probability]",
    modelAvailable ? `${(probability * 100).toFixed(2)}%` : "Unavailable"
  );
  const modelAlert = modelAvailable && Number(latest.prediction) === 1;
  phaseText(
    "[data-phase-model-status]",
    modelAvailable
      ? `${liveData.stale ? "STALE MODEL DATA" : modelAlert ? "MODEL SIGNAL: ALERT" : "MODEL SIGNAL: NO ALERT"} • Logistic Regression`
      : liveData.message || "Live model output unavailable."
  );

  let advisory = stage.advisory_category || "DATA_UNAVAILABLE";
  let advisoryReason = stage.advisory_explanation || "Current advisory unavailable.";
  if (
    modelAlert &&
    !liveData.stale &&
    !stage.stale &&
    stage.data_status === "FRESH" &&
    currentStage === "QUIET / BACKGROUND"
  ) {
    advisory = "ENHANCED_MONITORING";
    advisoryReason = "The existing Logistic Regression model signalled an alert while the flux-stage heuristic remains quiet. This is a research signal, not an official alert or operational instruction.";
  }
  phaseText("[data-phase-advisory]", advisory);
  phaseText("[data-phase-advisory-reason]", advisoryReason);

  updateRecoverySummary(recovery, stage);
  updateFlareEventTable(recovery);
  updateFlareCharts(recovery);
}

function updateRecoverySummary(recovery, stage) {
  const currentEvent = recovery.current_event;
  const latestEvent = recovery.latest_event;
  const displayEvent = currentEvent || latestEvent;

  phaseText(
    "[data-recovery-status]",
    recovery.recovery_status || "RECOVERY TIME UNAVAILABLE"
  );
  phaseText(
    "[data-recovery-start]",
    displayEvent && displayEvent.recovery_start_time_utc
      ? `Estimated recovery start: ${formatUtc(displayEvent.recovery_start_time_utc)}`
      : "Recovery start not observed."
  );

  const durationLabel = document.querySelector("[data-recovery-duration-label]");
  const durationValue = currentEvent
    ? currentEvent.recovery_duration_so_far_minutes
    : latestEvent && latestEvent.recovery_status === "RECOVERED"
      ? latestEvent.observed_recovery_duration_minutes
      : null;
  if (durationLabel) {
    durationLabel.textContent = currentEvent
      ? "RECOVERY DURATION SO FAR"
      : latestEvent && latestEvent.recovery_status === "RECOVERED"
        ? "OBSERVED RECOVERY DURATION"
        : "RECOVERY DURATION";
  }
  phaseText(
    "[data-recovery-duration]",
    durationValue == null
      ? "Not available"
      : formatDuration(durationValue)
  );

  phaseText(
    "[data-event-peak-flux]",
    displayEvent ? formatPhaseFlux(displayEvent.peak_flux) : "No event detected"
  );
  phaseText(
    "[data-event-peak-time]",
    displayEvent ? formatUtc(displayEvent.peak_time_utc) : "No detected event peak."
  );

  const estimatedReturn = recovery.estimated_return_to_background_time_utc;
  let projectionText = "Not projected";
  if (stage.stale || !recovery.available) {
    projectionText = "Unavailable";
  } else if (estimatedReturn) {
    projectionText = formatUtc(estimatedReturn);
  } else if (
    recovery.observed_recovery_duration_minutes != null &&
    recovery.recovery_status === "RECOVERED"
  ) {
    projectionText = "Already observed";
  }
  phaseText("[data-recovery-projection]", projectionText);
  phaseText(
    "[data-recovery-projection-reason]",
    stage.stale
      ? "Projection withheld because the latest GOES-18 data is stale."
      : recovery.estimated_return_reason || "No defensible projection is available."
  );
  phaseText(
    "[data-recovery-criteria]",
    recovery.criteria && recovery.criteria.definition
      ? recovery.criteria.definition
      : "Recovery criterion is unavailable."
  );
}

function updateFlareEventTable(recovery) {
  const table = document.querySelector("[data-flare-events-table]");
  if (!table) return;
  const events = Array.isArray(recovery.events) ? recovery.events : [];
  if (!events.length) {
    table.innerHTML = '<tr><td colspan="9" class="empty-row">No confirmed GOES-18 XRS-B events are present in the available observations.</td></tr>';
    return;
  }

  table.innerHTML = events.map(event => {
    const duration = event.recovery_status === "RECOVERED"
      ? event.observed_recovery_duration_minutes
      : event.recovery_duration_so_far_minutes;
    return `<tr>
      <td>${escapePhaseHtml(event.event_id || "Not available")}</td>
      <td>${escapePhaseHtml(formatUtc(event.start_time_utc))}</td>
      <td>${escapePhaseHtml(formatUtc(event.peak_time_utc))}</td>
      <td>${escapePhaseHtml(formatPhaseFlux(event.peak_flux))}</td>
      <td>${escapePhaseHtml(event.estimated_goes_class || "Below A-class threshold")}</td>
      <td>${escapePhaseHtml(event.stage || "UNKNOWN / INSUFFICIENT DATA")}</td>
      <td>${escapePhaseHtml(formatUtc(event.recovery_start_time_utc))}</td>
      <td>${escapePhaseHtml(duration == null ? "Not observed" : formatDuration(duration))}</td>
      <td>${escapePhaseHtml(event.recovery_status || "Unknown")}</td>
    </tr>`;
  }).join("");
}

function chartOptions() {
  return {
    responsive: true,
    maintainAspectRatio: false,
    interaction: { intersect: false, mode: "index" },
    plugins: {
      legend: {
        display: true,
        labels: { color: "#a8b7c8", boxWidth: 12, font: { size: 9 } }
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
        ticks: { color: "#7e91a6", maxTicksLimit: 8, maxRotation: 0 },
        grid: { color: "rgba(150,185,215,.07)" },
        title: { display: true, text: "TIME (UTC)", color: "#73869a", font: { size: 9 } }
      }
    }
  };
}

function updateFlareCharts(recovery) {
  const series = Array.isArray(recovery.series) ? recovery.series : [];
  const fluxCanvas = document.querySelector("[data-flare-flux-chart]");
  const stageCanvas = document.querySelector("[data-stage-timeline-chart]");
  const fluxState = document.querySelector("[data-flare-chart-state]");
  const stageState = document.querySelector("[data-stage-chart-state]");

  if (!series.length) {
    if (fluxState) {
      fluxState.hidden = false;
      fluxState.textContent = "Flux chart unavailable because valid observations are not available.";
    }
    if (stageState) {
      stageState.hidden = false;
      stageState.textContent = "Phase timeline unavailable because valid observations are not available.";
    }
    return;
  }

  if (typeof Chart === "undefined") {
    if (fluxState) {
      fluxState.hidden = false;
      fluxState.textContent = "Chart.js could not be loaded. The metrics and event table remain available.";
    }
    if (stageState) stageState.hidden = true;
    return;
  }
  if (fluxState) fluxState.hidden = true;
  if (stageState) stageState.hidden = true;

  const labels = series.map(point => {
    const date = new Date(point.time_utc);
    return Number.isNaN(date.getTime())
      ? "--"
      : date.toLocaleString("en-GB", {
        timeZone: "UTC",
        month: "short",
        day: "2-digit",
        hour: "2-digit",
        minute: "2-digit",
        hour12: false
      });
  });
  const latestEvent = recovery.latest_event;
  const peakIndex = latestEvent
    ? series.findIndex(point => point.time_utc === latestEvent.peak_time_utc)
    : -1;
  const peakValues = series.map((point, index) =>
    index === peakIndex ? Number(point.xrsb_flux) : null
  );

  if (fluxCanvas) {
    const options = chartOptions();
    options.scales.y = {
      type: "logarithmic",
      ticks: {
        color: "#7e91a6",
        callback: value => Number(value).toExponential(0)
      },
      grid: { color: "rgba(150,185,215,.07)" },
      title: { display: true, text: "X-RAY FLUX (W/m²)", color: "#73869a", font: { size: 9 } }
    };
    const data = {
      labels,
      datasets: [
        {
          label: "GOES-18 XRS-B flux",
          data: series.map(point => Number(point.xrsb_flux)),
          borderColor: "#ffad54",
          backgroundColor: "rgba(255,158,74,.08)",
          borderWidth: 1.6,
          pointRadius: 0,
          tension: 0.15,
          fill: true
        },
        {
          label: "Estimated background",
          data: series.map(point => point.background_flux == null ? null : Number(point.background_flux)),
          borderColor: "#72cfff",
          borderWidth: 1.2,
          borderDash: [4, 4],
          pointRadius: 0,
          tension: 0,
          fill: false
        },
        {
          label: "Recovery threshold",
          data: series.map(point => point.recovery_threshold_flux == null ? null : Number(point.recovery_threshold_flux)),
          borderColor: "#72dfaa",
          borderWidth: 1.2,
          borderDash: [7, 4],
          pointRadius: 0,
          tension: 0,
          fill: false
        },
        {
          label: "Latest detected event peak",
          data: peakValues,
          borderColor: "#ff826b",
          backgroundColor: "#ff826b",
          pointRadius: peakValues.map(value => value == null ? 0 : 6),
          pointHoverRadius: 7,
          showLine: false
        }
      ]
    };
    if (flareFluxChart) {
      flareFluxChart.data = data;
      flareFluxChart.options = options;
      flareFluxChart.update();
    } else {
      flareFluxChart = new Chart(fluxCanvas, { type: "line", data, options });
    }
  }

  if (stageCanvas) {
    const options = chartOptions();
    options.plugins.legend.display = false;
    options.scales.y = {
      min: 0,
      max: flareStageLabels.length - 1,
      ticks: {
        stepSize: 1,
        color: "#a8b7c8",
        callback: value => flareStageLabels[value] || ""
      },
      grid: { color: "rgba(150,185,215,.07)" },
      title: { display: true, text: "EXPERIMENTAL PHASE", color: "#73869a", font: { size: 9 } }
    };
    const data = {
      labels,
      datasets: [{
        label: "Estimated phase",
        data: series.map(point => flareStageCodes.get(point.stage) ?? flareStageCodes.get("UNKNOWN / INSUFFICIENT DATA")),
        borderColor: "#ffc96b",
        backgroundColor: "rgba(255,201,107,.08)",
        borderWidth: 1.5,
        pointRadius: 0,
        stepped: "after",
        fill: true
      }]
    };
    if (flareStageChart) {
      flareStageChart.data = data;
      flareStageChart.options = options;
      flareStageChart.update();
    } else {
      flareStageChart = new Chart(stageCanvas, { type: "line", data, options });
    }
  }
}

async function loadFlareDashboard() {
  const container = document.querySelector("[data-flare-dashboard]");
  if (!container) return;

  const [stageResult, recoveryResult, liveResult] = await Promise.all([
    getPhasePayload("/api/flare-stage"),
    getPhasePayload("/api/flare-recovery"),
    getPhasePayload("/api/live")
  ]);
  updatePhaseState(
    stageResult.payload || {},
    recoveryResult.payload || {},
    liveResult
  );
}

loadFlareDashboard();
setInterval(loadFlareDashboard, 60000);
