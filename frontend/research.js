let alarmChart = null;

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function numeric(value) {
  if (value === null || value === undefined || value === "") return null;
  const result = Number(value);
  return Number.isFinite(result) ? result : null;
}

function displayNumber(value) {
  const number = numeric(value);
  return number === null ? "—" : number.toLocaleString("en-US");
}

function displayRatio(value, digits) {
  const number = numeric(value);
  return number === null ? "—" : `${(number * 100).toFixed(digits === undefined ? 2 : digits)}%`;
}

function displayPercent(value, digits) {
  const number = numeric(value);
  return number === null ? "—" : `${number.toFixed(digits === undefined ? 2 : digits)}%`;
}

function displayDecimal(value, digits) {
  const number = numeric(value);
  return number === null ? "—" : number.toFixed(digits === undefined ? 3 : digits);
}

function displayTime(value, digits) {
  const number = numeric(value);
  return number === null ? "—" : `${number.toFixed(digits === undefined ? 1 : digits)} min`;
}

function displayModel(value) {
  if (!value) return "Unknown model";
  return String(value).replace(/_/g, " ");
}

function setDatasetState(name, dataset) {
  const state = document.querySelector(`[data-state="${name}"]`);
  const content = document.querySelector(`[data-content="${name}"]`);
  if (!state || !content) return;

  if (!dataset || !dataset.available || !dataset.rows || !dataset.rows.length) {
    state.textContent = dataset && dataset.error
      ? dataset.error
      : "No data is available for this section.";
    state.classList.add("is-error");
    content.hidden = true;
    return;
  }

  state.hidden = true;
  content.hidden = false;
}

function appendTableRows(target, rows, columns) {
  target.replaceChildren();
  rows.forEach(row => {
    const tableRow = document.createElement("tr");
    columns.forEach(column => {
      const cell = document.createElement("td");
      const value = column.value(row);
      cell.textContent = value === null || value === undefined || value === ""
        ? "—"
        : String(value);
      if (column.className) cell.className = column.className;
      if (column.title) cell.title = column.title(row);
      tableRow.appendChild(cell);
    });
    target.appendChild(tableRow);
  });
}

function renderConfusionMatrices(rows) {
  const container = document.querySelector("[data-confusion-matrices]");
  container.replaceChildren();

  rows.forEach(row => {
    const card = element("article", "panel confusion-card");
    card.appendChild(element("p", "eyebrow", "CONFUSION MATRIX"));
    card.appendChild(element("h3", "", displayModel(row.model)));

    const table = element("table", "confusion-matrix");
    table.setAttribute("aria-label", `Confusion matrix for ${displayModel(row.model)}`);
    const head = document.createElement("thead");
    const headerRow = document.createElement("tr");
    ["Observed / predicted", "No event", "M/X event"].forEach(label => {
      headerRow.appendChild(element("th", "", label));
    });
    head.appendChild(headerRow);
    table.appendChild(head);

    const body = document.createElement("tbody");
    [
      ["No event", row.true_negative, row.test_false_positive],
      ["M/X event", row.test_false_negative, row.test_true_positive],
    ].forEach(values => {
      const tr = document.createElement("tr");
      tr.appendChild(element("th", "", values[0]));
      const observedNegative = values[0] === "No event";
      tr.appendChild(element(
        "td",
        `matrix-value ${observedNegative ? "matrix-true" : "matrix-false"}`,
        displayNumber(values[1])
      ));
      tr.appendChild(element(
        "td",
        `matrix-value ${observedNegative ? "matrix-false" : "matrix-true"}`,
        displayNumber(values[2])
      ));
      body.appendChild(tr);
    });
    table.appendChild(body);
    card.appendChild(table);
    container.appendChild(card);
  });
}

function renderFalsePredictions(dataset) {
  setDatasetState("false_predictions", dataset);
  if (!dataset || !dataset.available || !dataset.rows.length) return;

  appendTableRows(
    document.querySelector("[data-false-summary-table]"),
    dataset.rows,
    [
      { value: row => displayModel(row.model) },
      { value: row => displayDecimal(row.threshold_selected_on_validation, 4) },
      { value: row => displayNumber(row.test_true_positive) },
      { value: row => displayNumber(row.test_false_positive) },
      { value: row => displayNumber(row.true_negative) },
      { value: row => displayNumber(row.test_false_negative) },
      { value: row => displayRatio(row.test_precision) },
      { value: row => displayRatio(row.test_recall) },
      { value: row => displayRatio(row.test_f1) },
    ]
  );
  renderConfusionMatrices(dataset.rows);
}

function getFalsePositiveReduction(row, baseline) {
  const recorded = numeric(row.false_positive_reduction_vs_baseline_pct);
  if (recorded !== null) {
    return { value: recorded, source: "Reported in the experiment output." };
  }

  const baselineCount = numeric(baseline && baseline.test_false_positive);
  const rowCount = numeric(row.test_false_positive);
  if (baselineCount === null || rowCount === null || baselineCount === 0) {
    return { value: null, source: "" };
  }

  return {
    value: ((baselineCount - rowCount) / baselineCount) * 100,
    source: "Calculated from the source false-positive counts.",
  };
}

function renderAlarmChart(rows) {
  const canvas = document.querySelector("[data-alarm-chart]");
  const fallback = document.querySelector("[data-alarm-chart-fallback]");
  if (typeof Chart === "undefined" || !canvas) {
    fallback.hidden = false;
    fallback.textContent = "Chart.js is unavailable. The comparison table below remains available.";
    return;
  }

  const metrics = [
    { key: "test_precision", label: "Precision" },
    { key: "test_recall", label: "Recall" },
    { key: "test_f1", label: "F1-score" },
    { key: "false_alarm_rate", label: "False-alarm rate" },
  ];
  const data = {
    labels: metrics.map(metric => metric.label),
    datasets: rows.map((row, index) => ({
      label: displayModel(row.model),
      data: metrics.map(metric => {
        const value = numeric(row[metric.key]);
        return value === null ? null : value * 100;
      }),
      backgroundColor: index === 0 ? "rgba(114,207,255,.62)" : "rgba(255,178,92,.68)",
      borderColor: index === 0 ? "#72cfff" : "#ffc96b",
      borderWidth: 1,
      borderRadius: 3,
    })),
  };
  const options = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
      legend: { labels: { color: "#b9c7d5", usePointStyle: true } },
      tooltip: {
        callbacks: { label: item => `${item.dataset.label}: ${item.parsed.y.toFixed(2)}%` },
      },
    },
    scales: {
      x: { ticks: { color: "#9daabd" }, grid: { color: "rgba(150,185,215,.07)" } },
      y: {
        beginAtZero: true,
        max: 100,
        ticks: { color: "#9daabd", callback: value => `${value}%` },
        grid: { color: "rgba(150,185,215,.07)" },
      },
    },
  };

  if (alarmChart) {
    alarmChart.data = data;
    alarmChart.options = options;
    alarmChart.update();
  } else {
    alarmChart = new Chart(canvas, { type: "bar", data, options });
  }
}

function renderAlarmComparison(dataset) {
  setDatasetState("false_alarm_comparison", dataset);
  if (!dataset || !dataset.available || !dataset.rows.length) return;

  const baseline = dataset.rows.find(row => String(row.model).toLowerCase() === "baseline")
    || dataset.rows[0];
  appendTableRows(
    document.querySelector("[data-alarm-table]"),
    dataset.rows,
    [
      { value: row => displayModel(row.model) },
      { value: row => displayNumber(row.test_false_positive) },
      { value: row => displayNumber(row.test_false_negative) },
      { value: row => displayRatio(row.false_alarm_rate) },
      { value: row => displayRatio(row.test_precision) },
      { value: row => displayRatio(row.test_recall) },
      { value: row => displayRatio(row.test_f1) },
      {
        value: row => {
          const reduction = getFalsePositiveReduction(row, baseline);
          return reduction.value === null ? "—" : displayPercent(reduction.value);
        },
        title: row => getFalsePositiveReduction(row, baseline).source,
      },
    ]
  );
  renderAlarmChart(dataset.rows);
}

function renderEventwise(dataset) {
  setDatasetState("eventwise_comparison", dataset);
  if (!dataset || !dataset.available || !dataset.rows.length) return;

  appendTableRows(
    document.querySelector("[data-eventwise-table]"),
    dataset.rows,
    [
      { value: row => displayModel(row.model) },
      { value: row => displayNumber(row.eligible_mx_events) },
      { value: row => displayNumber(row.matched_episodes) },
      { value: row => displayRatio(row.event_coverage) },
      { value: row => displayTime(row.median_lead_minutes) },
      { value: row => displayNumber(row.test_row_false_positives) },
      { value: row => displayNumber(row.test_row_false_negatives) },
      { value: row => displayNumber(row.alert_episodes) },
      { value: row => displayTime(row.longest_episode_minutes) },
    ]
  );
}

function advisoryPill(value) {
  const normalized = value ? String(value) : "UNKNOWN";
  const pill = element("span", "status-pill advisory-pill", normalized);
  pill.classList.add(
    normalized === "NORMAL_MONITORING" ? "advisory-normal"
      : normalized === "ENHANCED_MONITORING" ? "advisory-enhanced"
        : normalized === "OFFICIAL_ALERT_ACTIVE" ? "advisory-official"
          : normalized === "STALE_DATA" ? "advisory-stale"
            : normalized === "DATA_UNAVAILABLE" ? "advisory-unavailable"
              : "advisory-other"
  );
  return pill;
}

function renderSimulation(dataset) {
  setDatasetState("satellite_simulation", dataset);
  if (!dataset || !dataset.available || !dataset.rows.length) return;

  const target = document.querySelector("[data-simulation-table]");
  target.replaceChildren();
  dataset.rows.forEach(row => {
    const tr = document.createElement("tr");
    tr.appendChild(element("td", "", row.scenario || "—"));

    const categoryCell = document.createElement("td");
    categoryCell.appendChild(advisoryPill(row.advisory_level));
    tr.appendChild(categoryCell);

    const probability = numeric(row.probability);
    tr.appendChild(element("td", "", probability === null ? "—" : displayPercent(probability * 100)));
    tr.appendChild(element("td", "", displayTime(row.data_age_minutes)));

    const official = row.official_alert === true
      ? "True in this simulation scenario only"
      : row.official_alert === false
        ? "False in this simulation scenario"
        : "—";
    tr.appendChild(element("td", "", official));
    tr.appendChild(element("td", "advisory-explanation", row.advisory_message || "—"));
    target.appendChild(tr);
  });
}

function messageKey(row) {
  return `${row.product_id || ""}|${row.issue_datetime_utc || ""}`;
}

function appendMessageField(container, label, value, className) {
  const wrapper = element("div", "noaa-field");
  wrapper.appendChild(element("span", "noaa-field-label", label));
  wrapper.appendChild(element("span", className || "noaa-field-value", value || "Not provided in source data."));
  container.appendChild(wrapper);
}

function renderNoaa(classification, advisory) {
  const state = document.querySelector("[data-noaa-state]");
  const container = document.querySelector("[data-noaa-messages]");
  container.replaceChildren();

  if (!classification || !classification.available || !classification.rows.length) {
    state.textContent = classification && classification.error
      ? classification.error
      : "NOAA classification data is unavailable.";
    state.classList.add("is-error");
    return;
  }

  const advisoryRows = advisory && advisory.available ? advisory.rows : [];
  const advisoryByKey = new Map(advisoryRows.map(row => [messageKey(row), row]));
  const joinedRows = classification.rows.map(row => ({
    ...row,
    ...(advisoryByKey.get(messageKey(row)) || {}),
  }));
  state.hidden = true;

  if (!advisoryRows.length) {
    const note = element("p", "research-inline-note",
      advisory && advisory.error
        ? `${advisory.error} Displaying the available classification fields only.`
        : "Advisory enrichment is unavailable. Displaying classification fields only.");
    container.appendChild(note);
  }

  joinedRows.forEach(row => {
    const card = element("article", "panel noaa-message-card");
    const heading = element("div", "noaa-message-heading");
    const title = element("div");
    title.appendChild(element("p", "eyebrow", row.message_category || "SPACE WEATHER MESSAGE"));
    title.appendChild(element("h3", "", `${row.product_id || "Product"} · ${row.issue_datetime_utc || "Issue time unavailable"} UTC`));
    heading.appendChild(title);

    const validity = row.validity_status || "NOT PROVIDED";
    const isUnverified = validity === "VERIFY_OFFICIAL_VALIDITY";
    const validityPill = element(
      "span",
      `status-pill ${isUnverified ? "validity-unverified" : "validity-status"}`,
      isUnverified ? "UNVERIFIED — OFFICIAL REVIEW REQUIRED" : validity
    );
    heading.appendChild(validityPill);
    card.appendChild(heading);

    const fields = element("div", "noaa-fields");
    appendMessageField(fields, "Interpretation", row.interpretation);
    appendMessageField(fields, "Satellite advisory", row.satellite_advisory);
    appendMessageField(fields, "Advisory explanation", row.advisory_explanation);
    const modelProbability = numeric(row.solarflare_model_probability);
    if (modelProbability !== null) {
      appendMessageField(
        fields,
        "Model probability",
        displayPercent(modelProbability * 100)
      );
    } else {
      appendMessageField(fields, "Model probability", "Not joined to a live model probability.");
    }
    if (row.operational_control) {
      appendMessageField(fields, "Operational control", row.operational_control);
    }
    card.appendChild(fields);

    if (row.message) {
      const details = document.createElement("details");
      details.className = "noaa-source-message";
      details.appendChild(element("summary", "", "View source message text"));
      details.appendChild(element("pre", "", row.message));
      card.appendChild(details);
    }
    container.appendChild(card);
  });
}

function renderReport(report) {
  const state = document.querySelector("[data-report-state]");
  const text = document.querySelector("[data-report-text]");
  if (!report || !report.available || !report.text) {
    state.textContent = report && report.error ? report.error : "Research report is unavailable.";
    state.classList.add("is-error");
    text.hidden = true;
    return;
  }

  state.hidden = true;
  text.hidden = false;
  text.textContent = report.text;
}

function renderFileStatus(data) {
  const current = document.querySelector("[data-experiment-status]");
  const summary = document.querySelector("[data-research-state]");
  const files = document.querySelector("[data-file-status]");
  const count = data.status && Number.isFinite(Number(data.status.available_files))
    ? Number(data.status.available_files)
    : 0;
  const total = data.status && Number.isFinite(Number(data.status.total_files))
    ? Number(data.status.total_files)
    : 7;

  current.textContent = `${count} / ${total} OUTPUTS AVAILABLE`;
  current.classList.toggle("tag-warning", count < total);
  summary.textContent = `Research outputs loaded: ${count} of ${total} expected files.`;
  summary.classList.toggle("is-error", count === 0);

  const datasets = data.datasets || {};
  const datasetLabels = {
    eventwise_comparison: "Event-wise comparison",
    false_alarm_comparison: "False alarm model comparison",
    false_predictions: "False prediction summary",
    noaa_classification: "NOAA alert classification",
    satellite_advisory: "Satellite precautionary advisory v2",
    satellite_simulation: "Satellite precaution simulation",
  };
  const entries = Object.entries(datasets).map(([name, dataset]) => ({
    label: datasetLabels[name] || name.replace(/_/g, " "),
    available: Boolean(dataset && dataset.available),
    count: dataset && dataset.row_count ? dataset.row_count : 0,
    error: dataset && dataset.error,
  }));
  entries.push({
    label: "False prediction analysis report",
    available: Boolean(data.report && data.report.available),
    count: null,
    error: data.report && data.report.error,
  });

  files.replaceChildren();
  entries.forEach(entry => {
    const item = element("div", `file-status-item ${entry.available ? "file-available" : "file-missing"}`);
    item.setAttribute("role", "listitem");
    item.appendChild(element("strong", "file-status-label", entry.label));
    item.appendChild(element(
      "span",
      "file-status-value",
      entry.available
        ? (entry.count === null ? "Available" : `${entry.count} rows`)
        : (entry.error || "Unavailable")
    ));
    files.appendChild(item);
  });
}

async function loadResearchData() {
  const error = document.querySelector("[data-research-error]");
  try {
    const response = await fetch("/api/research");
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || "Research data could not be loaded.");
    }

    const datasets = data.datasets || {};
    renderFileStatus(data);
    renderFalsePredictions(datasets.false_predictions);
    renderAlarmComparison(datasets.false_alarm_comparison);
    renderEventwise(datasets.eventwise_comparison);
    renderSimulation(datasets.satellite_simulation);
    renderNoaa(datasets.noaa_classification, datasets.satellite_advisory);
    renderReport(data.report);
  } catch (loadError) {
    error.hidden = false;
    error.textContent = `Research dashboard unavailable: ${loadError.message}`;
    document.querySelector("[data-research-state]").textContent =
      "Research datasets could not be loaded.";
    document.querySelector("[data-research-state]").classList.add("is-error");
  }
}

loadResearchData();
