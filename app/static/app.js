const videoEl = document.getElementById("cameraVideo");
const canvasEl = document.getElementById("captureCanvas");
const captureBtn = document.getElementById("captureBtn");
const uploadBtn = document.getElementById("uploadBtn");
const fileInput = document.getElementById("fileInput");
const autoScanToggle = document.getElementById("autoScanToggle");
const cameraPicker = document.getElementById("cameraPicker");
const cameraSelect = document.getElementById("cameraSelect");
const cameraPlaceholder = document.getElementById("cameraPlaceholder");
const startCameraBtn = document.getElementById("startCameraBtn");
const errorBanner = document.getElementById("errorBanner");
const headerModelPill = document.getElementById("headerModelPill");
const contourChip = document.getElementById("contourChip");
const emptyState = document.getElementById("emptyState");
const predictionContent = document.getElementById("predictionContent");
const previewImage = document.getElementById("previewImage");
const predictedClass = document.getElementById("predictedClass");
const predictedConfidence = document.getElementById("predictedConfidence");
const predictedModel = document.getElementById("predictedModel");
const probabilitiesList = document.getElementById("probabilitiesList");
const featureGrid = document.getElementById("featureGrid");
const benchmarkList = document.getElementById("benchmarkList");
const datasetTotal = document.getElementById("datasetTotal");
const datasetNotice = document.getElementById("datasetNotice");
const datasetChart = document.getElementById("datasetChart");
const datasetRows = document.getElementById("datasetRows");
const histogramToolbar = document.getElementById("histogramToolbar");
const histogramBinRange = document.getElementById("histogramBinRange");
const histogramBinValue = document.getElementById("histogramBinValue");
const histogramBinSwatch = document.getElementById("histogramBinSwatch");
const histogramStatus = document.getElementById("histogramStatus");
const histogramGrid = document.getElementById("histogramGrid");
const sampleModeSep = document.getElementById("sampleModeSep");
const sampleModeGroup = document.getElementById("sampleModeGroup");
const btnSampleRepresentative = document.getElementById("btnSampleRepresentative");
const btnSampleRandom = document.getElementById("btnSampleRandom");
const formatCount = new Intl.NumberFormat("id-ID");
const formatDecimal = new Intl.NumberFormat("id-ID", { maximumFractionDigits: 1 });
const SVG_NS = "http://www.w3.org/2000/svg";

let activeStream = null;
let autoScanTimer = null;
let activeController = null;
let isPredicting = false;
let modelReady = false;
let lastPreviewUrl = null;
let modelNotice = "";
let runtimeError = "";

const GUIDE_BOX_RATIO = 0.56;

const FEATURE_LABELS = {
  R_mean: "R Mean",
  R_std: "R Std",
  R_skew: "R Skewness",
  G_mean: "G Mean",
  G_std: "G Std",
  G_skew: "G Skewness",
  B_mean: "B Mean",
  B_std: "B Std",
  B_skew: "B Skewness",
  area_ratio: "Rasio Area",
  circularity: "Circularity",
  aspect_ratio: "Aspect Ratio",
  solidity: "Solidity",
};

function renderErrorBanner() {
  const parts = [modelNotice, runtimeError].filter(Boolean);
  if (!parts.length) {
    errorBanner.textContent = "";
    errorBanner.hidden = true;
    return;
  }
  errorBanner.textContent = parts.join(" ");
  errorBanner.hidden = false;
}

function setModelNotice(message) {
  modelNotice = message;
  renderErrorBanner();
}

function setRuntimeError(message) {
  runtimeError = message;
  renderErrorBanner();
}

function stopAutoScan() {
  if (autoScanTimer) {
    clearInterval(autoScanTimer);
    autoScanTimer = null;
  }
  autoScanToggle.checked = false;
}

function stopCameraStream() {
  if (!activeStream) return;
  for (const track of activeStream.getTracks()) {
    track.stop();
  }
  activeStream = null;
}

async function populateCameras(currentDeviceId) {
  if (!navigator.mediaDevices?.enumerateDevices) return;
  const devices = await navigator.mediaDevices.enumerateDevices();
  const cameras = devices.filter((d) => d.kind === "videoinput");
  cameraSelect.innerHTML = "";
  if (cameras.length <= 1) {
    cameraPicker.hidden = true;
    return;
  }
  cameras.forEach((cam, idx) => {
    const option = document.createElement("option");
    option.value = cam.deviceId;
    option.textContent = cam.label || `Kamera ${idx + 1}`;
    if (cam.deviceId === currentDeviceId) {
      option.selected = true;
    }
    cameraSelect.appendChild(option);
  });
  cameraPicker.hidden = false;
}

async function startCamera(deviceId) {
  if (!navigator.mediaDevices?.getUserMedia) {
    stopAutoScan();
    cameraPlaceholder.hidden = false;
    captureBtn.disabled = true;
    autoScanToggle.disabled = true;
    setRuntimeError("Browser ini tidak mendukung akses kamera langsung. Gunakan tombol Upload Gambar.");
    return;
  }

  stopCameraStream();
  const videoConstraint = deviceId
    ? { deviceId: { exact: deviceId }, width: { ideal: 960 }, height: { ideal: 960 } }
    : { facingMode: "environment", width: { ideal: 960 }, height: { ideal: 960 } };

  try {
    activeStream = await navigator.mediaDevices.getUserMedia({ video: videoConstraint, audio: false });
    videoEl.srcObject = activeStream;
    cameraPlaceholder.hidden = true;
    autoScanToggle.disabled = !modelReady;
    captureBtn.disabled = !modelReady;
    setRuntimeError("");
    const trackSettings = activeStream.getVideoTracks()[0]?.getSettings();
    await populateCameras(trackSettings?.deviceId);
  } catch (err) {
    stopAutoScan();
    cameraPlaceholder.hidden = false;
    captureBtn.disabled = true;
    autoScanToggle.disabled = true;
    setRuntimeError(`Akses kamera gagal (${err.name || "izin ditolak"}). Gunakan tombol Upload Gambar.`);
  }
}

function renderBenchmarks(metrics) {
  benchmarkList.innerHTML = "";
  if (!metrics || !metrics.models) {
    const p = document.createElement("p");
    p.className = "muted-note";
    p.textContent = "Belum ada data evaluasi model.";
    benchmarkList.appendChild(p);
    return;
  }

  const entries = Object.entries(metrics.models);
  for (const [name, scores] of entries) {
    const row = document.createElement("div");
    row.className = name === metrics.best_model ? "benchmark-row is-best" : "benchmark-row";

    const label = document.createElement("span");
    label.textContent = name === metrics.best_model ? `${name} (Aktif)` : name;

    const val = document.createElement("span");
    const aucText = scores.roc_auc != null ? ` · AUC ${(scores.roc_auc * 100).toFixed(1)}%` : "";
    val.textContent = `Akurasi ${(scores.accuracy * 100).toFixed(1)}% · F1 ${(scores.f1_macro * 100).toFixed(1)}%${aucText}`;

    row.append(label, val);
    benchmarkList.appendChild(row);
  }
}

function renderDataset(metrics) {
  const counts = Object.entries(metrics?.class_counts ?? {})
    .filter(([, count]) => Number.isInteger(count) && count >= 0);
  const total = metrics?.sample_count;

  if (Number.isInteger(total) && total >= 0) {
    datasetTotal.textContent = formatCount.format(total);
  }
  if (!counts.length) {
    datasetNotice.textContent = "Rincian jumlah gambar per jenis kopi belum tersedia.";
    return;
  }

  const scale = Math.max(1, Math.ceil(Math.max(...counts.map(([, count]) => count)) / 100) * 100);
  for (const [name, count] of counts) {
    const row = datasetRows.insertRow();
    const label = document.createElement("th");
    label.scope = "row";
    label.textContent = name;
    row.append(label);

    const cell = row.insertCell();
    const value = document.createElement("span");
    value.textContent = formatCount.format(count);
    const bar = document.createElement("span");
    bar.className = "dataset-bar";
    bar.style.setProperty("--bar-width", `${count / scale * 100}%`);
    bar.setAttribute("aria-hidden", "true");
    cell.append(value, bar);
  }
  datasetChart.hidden = false;
  datasetNotice.hidden = true;
}

async function loadHealth() {
  try {
    const res = await fetch("/api/health");
    if (!res.ok) throw new Error("Gagal memuat status server.");
    const data = await res.json();
    modelReady = Boolean(data.model_loaded);

    if (modelReady) {
      const acc = data.metrics?.accuracy != null ? ` (${(data.metrics.accuracy * 100).toFixed(1)}%)` : "";
      headerModelPill.textContent = `Model: ${data.best_model_name}${acc}`;
      setModelNotice("");
      captureBtn.disabled = !activeStream;
      autoScanToggle.disabled = !activeStream;
    } else {
      headerModelPill.textContent = "Model belum dilatih";
      captureBtn.disabled = true;
      autoScanToggle.disabled = true;
      setModelNotice("Model klasifikasi belum tersedia. Jalankan pelatihan dataset terlebih dahulu.");
    }
    renderBenchmarks(data.metrics);
    renderDataset(data.metrics);
  } catch {
    headerModelPill.textContent = "Server tidak terhubung";
    setModelNotice("Gagal menghubungi server backend.");
    datasetNotice.textContent = "Dataset gagal dimuat. Muat ulang halaman untuk mencoba lagi.";
  }
}

function updatePreview(blob) {
  if (lastPreviewUrl) {
    URL.revokeObjectURL(lastPreviewUrl);
  }
  lastPreviewUrl = URL.createObjectURL(blob);
  previewImage.src = lastPreviewUrl;
  previewImage.hidden = false;
}

function renderPrediction(data) {
  emptyState.hidden = true;
  predictionContent.hidden = false;

  predictedClass.textContent = data.predicted_class;
  predictedConfidence.textContent = `${(data.confidence * 100).toFixed(1)}%`;
  predictedModel.textContent = data.model_name || "-";

  contourChip.hidden = false;
  if (data.contour_detected) {
    contourChip.textContent = "Kontur biji terdeteksi";
    contourChip.className = "status-chip is-ok";
  } else {
    contourChip.textContent = "Kontur kurang jelas (latar polos disarankan)";
    contourChip.className = "status-chip is-warn";
  }

  probabilitiesList.innerHTML = "";
  const sortedProbs = Object.entries(data.probabilities).sort((a, b) => b[1] - a[1]);
  for (const [clsName, prob] of sortedProbs) {
    const row = document.createElement("div");
    row.className = "prob-row";

    const header = document.createElement("div");
    header.className = "prob-header";
    const nameSpan = document.createElement("span");
    nameSpan.textContent = clsName;
    const pctSpan = document.createElement("span");
    pctSpan.textContent = `${(prob * 100).toFixed(1)}%`;
    header.append(nameSpan, pctSpan);

    const progress = document.createElement("progress");
    progress.max = 1;
    progress.value = prob;
    progress.setAttribute("aria-label", `Probabilitas ${clsName}`);

    row.append(header, progress);
    probabilitiesList.appendChild(row);
  }

  featureGrid.innerHTML = "";
  for (const [key, label] of Object.entries(FEATURE_LABELS)) {
    const box = document.createElement("div");
    box.className = "feature-item";
    const dt = document.createElement("dt");
    dt.textContent = label;
    const dd = document.createElement("dd");
    const val = data.feature_summary?.[key];
    dd.textContent = val != null ? String(val) : "-";
    box.append(dt, dd);
    featureGrid.appendChild(box);
  }
}

async function classifyBlob(blob, filename = "frame.jpg", { interrupt = false } = {}) {
  if (!modelReady) {
    setModelNotice("Model klasifikasi belum tersedia. Jalankan pelatihan dataset terlebih dahulu.");
    return;
  }
  if (isPredicting) {
    if (!interrupt || !activeController) return;
    activeController.abort();
  }

  const controller = new AbortController();
  activeController = controller;
  isPredicting = true;
  captureBtn.disabled = true;

  try {
    const formData = new FormData();
    formData.append("file", blob, filename);

    const res = await fetch("/api/predict", {
      method: "POST",
      body: formData,
      signal: controller.signal,
    });
    const data = await res.json();
    if (!res.ok) {
      setRuntimeError(data.detail || "Gagal mengklasifikasikan gambar.");
      return;
    }
    updatePreview(blob);
    setRuntimeError("");
    renderPrediction(data);
  } catch (err) {
    if (err.name === "AbortError") return;
    setRuntimeError("Terjadi kesalahan koneksi saat mengirim gambar ke server.");
  } finally {
    if (activeController === controller) {
      activeController = null;
      isPredicting = false;
      captureBtn.disabled = !activeStream || !modelReady;
    }
  }
}

function captureAndPredict() {
  if (!activeStream || videoEl.readyState < 2 || isPredicting) return;
  const vw = videoEl.videoWidth;
  const vh = videoEl.videoHeight;
  if (!vw || !vh) return;

  const stageSide = Math.min(vw, vh);
  const cropSide = Math.max(1, Math.round(stageSide * GUIDE_BOX_RATIO));
  const sx = Math.floor((vw - cropSide) / 2);
  const sy = Math.floor((vh - cropSide) / 2);

  const ctx = canvasEl.getContext("2d");
  ctx.drawImage(videoEl, sx, sy, cropSide, cropSide, 0, 0, canvasEl.width, canvasEl.height);
  canvasEl.toBlob((blob) => {
    if (blob) {
      classifyBlob(blob, "camera.jpg");
    }
  }, "image/jpeg", 0.92);
}

captureBtn.addEventListener("click", captureAndPredict);
uploadBtn.addEventListener("click", () => fileInput.click());

fileInput.addEventListener("change", () => {
  const file = fileInput.files?.[0];
  if (file) {
    stopAutoScan();
    classifyBlob(file, file.name, { interrupt: true });
    fileInput.value = "";
  }
});

autoScanToggle.addEventListener("change", () => {
  if (autoScanTimer) {
    clearInterval(autoScanTimer);
    autoScanTimer = null;
  }
  if (autoScanToggle.checked) {
    captureAndPredict();
    autoScanTimer = setInterval(captureAndPredict, 1500);
  }
});

cameraSelect.addEventListener("change", () => {
  startCamera(cameraSelect.value);
});

startCameraBtn.addEventListener("click", async () => {
  startCameraBtn.disabled = true;
  try {
    await startCamera();
  } finally {
    startCameraBtn.disabled = false;
  }
});

window.addEventListener("beforeunload", stopCameraStream);

const CHANNEL_LABELS = {
  rgb: "Rata-rata RGB",
  r: "Red (R)",
  g: "Green (G)",
  b: "Blue (B)",
};

const SAMPLE_SERIES = [
  { color: "#17594a", dash: "", width: 2.3 },
  { color: "#0b5ed7", dash: "7 3", width: 2.0 },
  { color: "#c25e00", dash: "2.5 2.5", width: 2.0 },
];

const CHART_BOX = {
  width: 680,
  height: 250,
  left: 62,
  right: 18,
  top: 16,
  bottom: 42,
};

const histogramState = {
  data: null,
  channel: "rgb",
  scale: "linear",
  mode: "representative",
  inspectedBin: 225,
  loading: false,
};

let activeChartRefs = [];

function svgEl(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [key, val] of Object.entries(attrs)) {
    el.setAttribute(key, String(val));
  }
  return el;
}

function getSeriesValues(sample, channel) {
  const hist = sample.histograms;
  if (channel === "rgb") {
    const len = hist.r.length;
    const avg = new Array(len);
    for (let i = 0; i < len; i += 1) {
      avg[i] = (hist.r[i] + hist.g[i] + hist.b[i]) / 3;
    }
    return avg;
  }
  return hist[channel] || [];
}

function formatPixelValue(value, channel) {
  if (channel === "rgb" && value > 0 && value < 100 && !Number.isInteger(value)) {
    return formatDecimal.format(value);
  }
  return formatCount.format(Math.round(value));
}

function computeNiceLinearMax(maxVal) {
  if (maxVal <= 10) return 10;
  const rawStep = maxVal / 4;
  const power = 10 ** Math.floor(Math.log10(rawStep));
  const scaled = rawStep / power;
  let niceUnit = 10;
  if (scaled <= 1) niceUnit = 1;
  else if (scaled <= 2) niceUnit = 2;
  else if (scaled <= 2.5) niceUnit = 2.5;
  else if (scaled <= 5) niceUnit = 5;
  return niceUnit * power * 4;
}

function computeSharedYScale(classesData, channel, scale) {
  let maxVal = 0;
  for (const cls of classesData) {
    for (const sample of cls.samples) {
      const vals = getSeriesValues(sample, channel);
      for (let i = 0; i < vals.length; i += 1) {
        if (vals[i] > maxVal) maxVal = vals[i];
      }
    }
  }

  const plotTop = CHART_BOX.top;
  const plotBottom = CHART_BOX.height - CHART_BOX.bottom;
  const plotHeight = plotBottom - plotTop;

  if (scale === "log") {
    const maxLog = Math.max(2, Math.ceil(Math.log10(maxVal + 1)));
    const ticks = [0];
    for (let p = 1; p <= maxLog; p += 1) {
      ticks.push(10 ** p);
    }
    return {
      ticks,
      yFor: (v) => {
        const ratio = Math.log10(Math.max(0, v) + 1) / maxLog;
        return plotBottom - ratio * plotHeight;
      },
    };
  }

  const niceMax = computeNiceLinearMax(maxVal);
  const ticks = [0, niceMax * 0.25, niceMax * 0.5, niceMax * 0.75, niceMax];
  return {
    ticks,
    yFor: (v) => plotBottom - (Math.max(0, v) / niceMax) * plotHeight,
  };
}

function xForBin(bin, binsCount = 256) {
  const plotWidth = CHART_BOX.width - CHART_BOX.left - CHART_BOX.right;
  return CHART_BOX.left + (bin / Math.max(1, binsCount - 1)) * plotWidth;
}

function findPeakBin(values) {
  let peakBin = 0;
  let peakVal = -1;
  for (let i = 0; i < values.length; i += 1) {
    if (values[i] > peakVal) {
      peakVal = values[i];
      peakBin = i;
    }
  }
  return { peakBin, peakVal };
}

function updateBinSwatch(bin, channel) {
  if (channel === "r") {
    histogramBinSwatch.style.backgroundColor = `rgb(${bin}, 0, 0)`;
  } else if (channel === "g") {
    histogramBinSwatch.style.backgroundColor = `rgb(0, ${bin}, 0)`;
  } else if (channel === "b") {
    histogramBinSwatch.style.backgroundColor = `rgb(0, 0, ${bin})`;
  } else {
    histogramBinSwatch.style.backgroundColor = `rgb(${bin}, ${bin}, ${bin})`;
  }
}

function updateInspectedBin(bin) {
  const clamped = Math.max(0, Math.min(255, Math.round(bin)));
  histogramState.inspectedBin = clamped;
  histogramBinRange.value = String(clamped);
  histogramBinValue.textContent = String(clamped);
  updateBinSwatch(clamped, histogramState.channel);

  const xPos = xForBin(clamped);
  for (const ref of activeChartRefs) {
    ref.crosshair.setAttribute("x1", xPos.toFixed(2));
    ref.crosshair.setAttribute("x2", xPos.toFixed(2));
    ref.binLabel.textContent = String(clamped);
    ref.tableBinHeader.textContent = `Piksel di ${clamped}`;

    for (const sRef of ref.samples) {
      const val = sRef.values[clamped] ?? 0;
      const yPos = ref.yFor(val);
      sRef.dot.setAttribute("cx", xPos.toFixed(2));
      sRef.dot.setAttribute("cy", yPos.toFixed(2));
      const formatted = formatPixelValue(val, histogramState.channel);
      sRef.countEl.textContent = `${formatted} px`;
      sRef.tableCellEl.textContent = formatted;
    }
  }
}

function buildSwatchSvg(seriesStyle) {
  const svg = svgEl("svg", {
    class: "sample-swatch-svg",
    viewBox: "0 0 24 10",
    "aria-hidden": "true",
  });
  const line = svgEl("line", {
    x1: 0,
    y1: 5,
    x2: 24,
    y2: 5,
    stroke: seriesStyle.color,
    "stroke-width": 2.6,
    "stroke-linecap": "round",
  });
  if (seriesStyle.dash) {
    line.setAttribute("stroke-dasharray", seriesStyle.dash);
  }
  svg.appendChild(line);
  return svg;
}

function buildHistogramCard(clsEntry, yScale, channel, scale) {
  const plotLeft = CHART_BOX.left;
  const plotRight = CHART_BOX.width - CHART_BOX.right;
  const plotTop = CHART_BOX.top;
  const plotBottom = CHART_BOX.height - CHART_BOX.bottom;
  const channelLabel = CHANNEL_LABELS[channel];

  const card = document.createElement("article");
  card.className = "card histogram-card";

  const head = document.createElement("div");
  head.className = "histogram-card-head";
  const heading = document.createElement("h3");
  heading.textContent = clsEntry.name;

  const chip = document.createElement("span");
  const simPct = (clsEntry.similarity * 100).toFixed(1).replace(".", ",");
  chip.className = clsEntry.similarity >= 0.85 ? "status-chip is-ok" : "status-chip is-warn";
  chip.textContent = `Kemiripan pola ${simPct}%`;
  head.append(heading, chip);

  const body = document.createElement("div");
  body.className = "histogram-card-body";

  const figure = document.createElement("figure");
  figure.className = "histogram-figure";

  const svg = svgEl("svg", {
    class: "histogram-svg",
    viewBox: `0 0 ${CHART_BOX.width} ${CHART_BOX.height}`,
    role: "img",
    "aria-label": `Grafik garis distribusi warna ${channelLabel} untuk 3 sampel kopi ${clsEntry.name}`,
  });
  const titleEl = svgEl("title");
  titleEl.textContent = `Grafik garis ${channelLabel} — 3 sampel kopi ${clsEntry.name} (kode warna 0 sampai 255)`;
  svg.appendChild(titleEl);

  for (const tickVal of yScale.ticks) {
    const y = yScale.yFor(tickVal);
    svg.appendChild(
      svgEl("line", {
        class: "chart-grid-line",
        x1: plotLeft,
        y1: y.toFixed(2),
        x2: plotRight,
        y2: y.toFixed(2),
      })
    );
    const label = svgEl("text", {
      class: "chart-tick-label",
      x: plotLeft - 8,
      y: (y + 3.5).toFixed(2),
      "text-anchor": "end",
    });
    label.textContent = formatCount.format(Math.round(tickVal));
    svg.appendChild(label);
  }

  for (const tickBin of [0, 50, 100, 150, 200, 255]) {
    const x = xForBin(tickBin);
    svg.appendChild(
      svgEl("line", {
        class: "chart-grid-line",
        x1: x.toFixed(2),
        y1: plotTop,
        x2: x.toFixed(2),
        y2: plotBottom,
      })
    );
    const label = svgEl("text", {
      class: "chart-tick-label",
      x: x.toFixed(2),
      y: plotBottom + 16,
      "text-anchor": "middle",
    });
    label.textContent = String(tickBin);
    svg.appendChild(label);
  }

  svg.appendChild(
    svgEl("line", { class: "chart-axis-line", x1: plotLeft, y1: plotBottom, x2: plotRight, y2: plotBottom })
  );
  svg.appendChild(
    svgEl("line", { class: "chart-axis-line", x1: plotLeft, y1: plotTop, x2: plotLeft, y2: plotBottom })
  );

  const xTitle = svgEl("text", {
    class: "chart-axis-title",
    x: (plotLeft + plotRight) / 2,
    y: CHART_BOX.height - 6,
    "text-anchor": "middle",
  });
  xTitle.textContent = "Kode warna (0–255)";
  svg.appendChild(xTitle);

  const yTitle = svgEl("text", {
    class: "chart-axis-title",
    x: 15,
    y: (plotTop + plotBottom) / 2,
    "text-anchor": "middle",
    transform: `rotate(-90 15 ${(plotTop + plotBottom) / 2})`,
  });
  yTitle.textContent = scale === "log" ? "Jumlah piksel (log)" : "Jumlah piksel";
  svg.appendChild(yTitle);

  const seriesValuesList = clsEntry.samples.map((sample) => getSeriesValues(sample, channel));
  const dots = [];

  seriesValuesList.forEach((values, idx) => {
    const style = SAMPLE_SERIES[idx % SAMPLE_SERIES.length];
    const parts = new Array(values.length);
    for (let bin = 0; bin < values.length; bin += 1) {
      const cmd = bin === 0 ? "M" : "L";
      parts[bin] = `${cmd}${xForBin(bin, values.length).toFixed(1)},${yScale.yFor(values[bin]).toFixed(1)}`;
    }
    const pathAttrs = {
      d: parts.join(" "),
      fill: "none",
      stroke: style.color,
      "stroke-width": style.width,
      "stroke-opacity": 0.9,
      "stroke-linejoin": "round",
      "stroke-linecap": "round",
    };
    if (style.dash) {
      pathAttrs["stroke-dasharray"] = style.dash;
    }
    svg.appendChild(svgEl("path", pathAttrs));
  });

  const crosshair = svgEl("line", {
    class: "chart-crosshair",
    x1: plotLeft,
    y1: plotTop,
    x2: plotLeft,
    y2: plotBottom,
  });
  svg.appendChild(crosshair);

  seriesValuesList.forEach((_, idx) => {
    const style = SAMPLE_SERIES[idx % SAMPLE_SERIES.length];
    const dot = svgEl("circle", {
      class: "chart-dot",
      r: 4,
      cx: plotLeft,
      cy: plotBottom,
      fill: style.color,
    });
    svg.appendChild(dot);
    dots.push(dot);
  });

  const hitArea = svgEl("rect", {
    class: "chart-hit-area",
    x: plotLeft,
    y: plotTop,
    width: plotRight - plotLeft,
    height: plotBottom - plotTop,
  });
  const handlePointer = (event) => {
    const rect = hitArea.getBoundingClientRect();
    if (!rect.width) return;
    const ratio = (event.clientX - rect.left) / rect.width;
    updateInspectedBin(ratio * 255);
  };
  hitArea.addEventListener("pointermove", handlePointer);
  hitArea.addEventListener("pointerdown", handlePointer);
  svg.appendChild(hitArea);

  const figcaption = document.createElement("figcaption");
  figcaption.className = "visually-hidden";
  figcaption.textContent = `Distribusi piksel ${channelLabel} untuk 3 sampel kopi ${clsEntry.name} pada rentang kode warna 0 hingga 255.`;
  figure.append(svg, figcaption);

  const sidebar = document.createElement("div");
  sidebar.className = "histogram-sidebar";

  const readoutHead = document.createElement("div");
  readoutHead.className = "sidebar-readout-head";
  const codeWrap = document.createElement("span");
  codeWrap.append("Kode warna ");
  const binLabel = document.createElement("strong");
  binLabel.textContent = String(histogramState.inspectedBin);
  codeWrap.append(binLabel);
  const chanSpan = document.createElement("span");
  chanSpan.textContent = channelLabel;
  readoutHead.append(codeWrap, chanSpan);

  const legend = document.createElement("ul");
  legend.className = "sample-legend";

  const details = document.createElement("details");
  details.className = "histogram-details";
  const summary = document.createElement("summary");
  summary.textContent = "Ringkasan angka 3 sampel";
  const table = document.createElement("table");
  table.className = "sample-summary-table";
  const caption = document.createElement("caption");
  caption.textContent = `Statistik RGB dan puncak distribusi 3 sampel ${clsEntry.name}`;
  const thead = document.createElement("thead");
  const headRow = thead.insertRow();
  const tableBinHeader = document.createElement("th");
  tableBinHeader.scope = "col";
  tableBinHeader.textContent = `Piksel di ${histogramState.inspectedBin}`;
  for (const text of ["Sampel", "R Mean", "G Mean", "B Mean", "Puncak (X)"]) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = text;
    headRow.appendChild(th);
  }
  headRow.appendChild(tableBinHeader);
  const tbody = document.createElement("tbody");

  const sampleRefs = [];
  clsEntry.samples.forEach((sample, idx) => {
    const style = SAMPLE_SERIES[idx % SAMPLE_SERIES.length];
    const values = seriesValuesList[idx];
    const { peakBin } = findPeakBin(values);

    const item = document.createElement("li");
    item.className = "sample-legend-item";

    const thumbBox = document.createElement("div");
    thumbBox.className = "sample-thumb";
    const img = document.createElement("img");
    img.src = sample.image_url;
    img.alt = `Sampel ${idx + 1} kopi ${clsEntry.name} (${sample.filename})`;
    img.width = 44;
    img.height = 44;
    img.loading = "lazy";
    thumbBox.appendChild(img);

    const meta = document.createElement("div");
    meta.className = "sample-meta";
    const nameRow = document.createElement("div");
    nameRow.className = "sample-name-row";
    const fileSpan = document.createElement("span");
    fileSpan.className = "sample-filename";
    fileSpan.textContent = sample.filename;
    nameRow.append(buildSwatchSvg(style), fileSpan);

    const peakEl = document.createElement("p");
    peakEl.className = "sample-peak";
    peakEl.textContent = `Puncak di kode ${peakBin}`;
    meta.append(nameRow, peakEl);

    const countEl = document.createElement("span");
    countEl.className = "sample-bin-count";
    countEl.textContent = "0 px";

    item.append(thumbBox, meta, countEl);
    legend.appendChild(item);

    const row = tbody.insertRow();
    const rowHeader = document.createElement("th");
    rowHeader.scope = "row";
    rowHeader.textContent = sample.filename;
    row.appendChild(rowHeader);
    for (const key of ["R_mean", "G_mean", "B_mean"]) {
      const td = row.insertCell();
      const statVal = sample.stats?.[key];
      td.textContent = statVal != null ? formatDecimal.format(statVal) : "-";
    }
    const peakCell = row.insertCell();
    peakCell.textContent = String(peakBin);
    const binCountCell = row.insertCell();
    binCountCell.textContent = "0";

    sampleRefs.push({
      values,
      dot: dots[idx],
      countEl,
      tableCellEl: binCountCell,
    });
  });

  table.append(caption, thead, tbody);
  details.append(summary, table);
  sidebar.append(readoutHead, legend);
  body.append(figure, sidebar);
  card.append(head, body, details);

  return {
    card,
    ref: {
      crosshair,
      binLabel,
      tableBinHeader,
      yFor: yScale.yFor,
      samples: sampleRefs,
    },
  };
}

function renderSampleHistograms() {
  const data = histogramState.data;
  if (!data || !Array.isArray(data.classes) || !data.classes.length) {
    histogramGrid.hidden = true;
    return;
  }

  const yScale = computeSharedYScale(data.classes, histogramState.channel, histogramState.scale);
  histogramGrid.innerHTML = "";
  activeChartRefs = [];

  for (const clsEntry of data.classes) {
    const built = buildHistogramCard(clsEntry, yScale, histogramState.channel, histogramState.scale);
    histogramGrid.appendChild(built.card);
    activeChartRefs.push(built.ref);
  }

  histogramGrid.hidden = false;
  updateInspectedBin(histogramState.inspectedBin);
}

function syncToolbarState() {
  for (const btn of histogramToolbar.querySelectorAll("[data-channel]")) {
    btn.setAttribute("aria-pressed", String(btn.dataset.channel === histogramState.channel));
  }
  for (const btn of histogramToolbar.querySelectorAll("[data-scale]")) {
    btn.setAttribute("aria-pressed", String(btn.dataset.scale === histogramState.scale));
  }
  btnSampleRepresentative.setAttribute("aria-pressed", String(histogramState.mode === "representative"));
}

function setupToolbarKeyboardFallback() {
  if ("focusGroup" in HTMLElement.prototype) {
    return () => {};
  }

  const getVisibleButtons = () =>
    Array.from(histogramToolbar.querySelectorAll("button")).filter(
      (btn) => !btn.closest("[hidden]") && !btn.hidden
    );

  const syncTabIndexes = (activeBtn) => {
    const items = getVisibleButtons();
    if (!items.length) return;
    const chosen = items.includes(activeBtn) ? activeBtn : items[0];
    items.forEach((btn) => {
      btn.tabIndex = btn === chosen ? 0 : -1;
    });
  };

  syncTabIndexes(null);

  histogramToolbar.addEventListener("focusin", ({ target }) => {
    if (target instanceof HTMLButtonElement) {
      syncTabIndexes(target);
    }
  });

  histogramToolbar.addEventListener("keydown", (event) => {
    const items = getVisibleButtons();
    const currentIndex = items.indexOf(document.activeElement);
    if (currentIndex === -1) return;

    const rtl = getComputedStyle(histogramToolbar).direction === "rtl";
    let nextIndex = null;
    if (event.key === "ArrowRight") nextIndex = (currentIndex + (rtl ? -1 : 1) + items.length) % items.length;
    else if (event.key === "ArrowLeft") nextIndex = (currentIndex + (rtl ? 1 : -1) + items.length) % items.length;
    else if (event.key === "Home") nextIndex = 0;
    else if (event.key === "End") nextIndex = items.length - 1;

    if (nextIndex !== null) {
      event.preventDefault();
      syncTabIndexes(items[nextIndex]);
      items[nextIndex].focus();
    }
  });

  return () => {
    const active = histogramToolbar.contains(document.activeElement) ? document.activeElement : null;
    syncTabIndexes(active);
  };
}

const syncToolbarTabOrder = setupToolbarKeyboardFallback();

async function loadSampleHistograms(mode = "representative") {
  if (histogramState.loading) return;
  histogramState.loading = true;
  btnSampleRandom.setAttribute("aria-disabled", "true");
  btnSampleRepresentative.setAttribute("aria-disabled", "true");

  try {
    const res = await fetch(`/api/sample-histograms?mode=${encodeURIComponent(mode)}`);
    if (!res.ok) throw new Error("Gagal memuat grafik sampel.");
    const data = await res.json();

    histogramState.data = data;
    histogramState.mode = data.mode || mode;

    const hasRandom = Boolean(data.random_available);
    sampleModeSep.hidden = !hasRandom;
    sampleModeGroup.hidden = !hasRandom;
    syncToolbarTabOrder();

    const firstSample = data.classes?.[0]?.samples?.[0];
    if (firstSample && mode === "representative" && activeChartRefs.length === 0) {
      const { peakBin } = findPeakBin(getSeriesValues(firstSample, histogramState.channel));
      histogramState.inspectedBin = peakBin;
    }

    syncToolbarState();
    renderSampleHistograms();

    const modeDesc =
      histogramState.mode === "random"
        ? "Menampilkan 3 sampel acak dari dataset untuk tiap jenis kopi."
        : "Menampilkan 3 sampel representatif dari dataset untuk tiap jenis kopi (arahkan kursor ke grafik atau geser pengatur kode warna).";
    histogramStatus.textContent = modeDesc;
  } catch {
    histogramGrid.hidden = true;
    histogramStatus.textContent = "Grafik distribusi warna sampel belum tersedia.";
  } finally {
    histogramState.loading = false;
    btnSampleRandom.removeAttribute("aria-disabled");
    btnSampleRepresentative.removeAttribute("aria-disabled");
  }
}

histogramToolbar.addEventListener("click", (event) => {
  const btn = event.target.closest("button");
  if (!btn || btn.getAttribute("aria-disabled") === "true") return;

  if (btn.dataset.channel) {
    histogramState.channel = btn.dataset.channel;
    syncToolbarState();
    renderSampleHistograms();
    histogramStatus.textContent = `Menampilkan kanal ${CHANNEL_LABELS[histogramState.channel]}.`;
    return;
  }

  if (btn.dataset.scale) {
    histogramState.scale = btn.dataset.scale;
    syncToolbarState();
    renderSampleHistograms();
    histogramStatus.textContent =
      histogramState.scale === "log"
        ? "Skala sumbu Y diubah ke logaritmik."
        : "Skala sumbu Y diubah ke linear.";
    return;
  }

  if (btn === btnSampleRepresentative) {
    if (histogramState.mode !== "representative") {
      loadSampleHistograms("representative");
    }
    return;
  }

  if (btn === btnSampleRandom) {
    loadSampleHistograms("random");
  }
});

histogramBinRange.addEventListener("input", () => {
  updateInspectedBin(Number(histogramBinRange.value));
});

async function init() {
  await Promise.all([loadHealth(), loadSampleHistograms("representative")]);
}

init();
