const DEFAULT_PATTERNS = [
  { name: "zero_01.bmp", classId: 0, rows: ["01110", "10001", "10011", "10101", "11001", "10001", "01110"] },
  { name: "zero_02.bmp", classId: 0, rows: ["01110", "10001", "10001", "10101", "10001", "10001", "01110"] },
  { name: "zero_03.bmp", classId: 0, rows: ["11110", "10001", "10001", "10001", "10001", "10001", "11110"] },
  { name: "zero_04.bmp", classId: 0, rows: ["01110", "11001", "10001", "10001", "10001", "10011", "01110"] },
  { name: "zero_05.bmp", classId: 0, rows: ["01110", "10001", "11001", "10101", "10011", "10001", "01110"] },
  { name: "zero_06.bmp", classId: 0, rows: ["11111", "10001", "10001", "10001", "10001", "10001", "11111"] },
  { name: "one_01.bmp", classId: 1, rows: ["00100", "01100", "00100", "00100", "00100", "00100", "01110"] },
  { name: "one_02.bmp", classId: 1, rows: ["00100", "01100", "10100", "00100", "00100", "00100", "11111"] },
  { name: "one_03.bmp", classId: 1, rows: ["00010", "00110", "01010", "00010", "00010", "00010", "01110"] },
  { name: "one_04.bmp", classId: 1, rows: ["00100", "01100", "00100", "00100", "00100", "01100", "11110"] },
  { name: "one_05.bmp", classId: 1, rows: ["00100", "01100", "00100", "00100", "10100", "00100", "11111"] },
  { name: "one_06.bmp", classId: 1, rows: ["00010", "00110", "00010", "00010", "00010", "00010", "00111"] },
];

const els = {
  tabs: document.querySelectorAll(".tab"),
  views: document.querySelectorAll(".view"),
  sampleGrid: document.getElementById("sample-grid"),
  sampleSummary: document.getElementById("sample-summary"),
  trainInput: document.getElementById("train-file-input"),
  recognizeInput: document.getElementById("recognize-file-input"),
  loadDemo: document.getElementById("load-demo"),
  inputWidth: document.getElementById("input-width"),
  inputHeight: document.getElementById("input-height"),
  inputCount: document.getElementById("input-count"),
  classCount: document.getElementById("class-count"),
  learningRate: document.getElementById("learning-rate"),
  maxEpochs: document.getElementById("max-epochs"),
  errorThreshold: document.getElementById("error-threshold"),
  shuffle: document.getElementById("shuffle-samples"),
  logEachSample: document.getElementById("log-each-sample"),
  trainButton: document.getElementById("train-button"),
  resetModel: document.getElementById("reset-model"),
  trainStatus: document.getElementById("train-status"),
  weightsTable: document.getElementById("weights-table"),
  protocolTable: document.getElementById("protocol-table"),
  copyProtocol: document.getElementById("copy-protocol"),
  recognizeSelect: document.getElementById("recognize-select"),
  recognitionPreview: document.getElementById("recognition-preview"),
  inputVector: document.getElementById("input-vector"),
  recognizedClass: document.getElementById("recognized-class"),
  recognizedNote: document.getElementById("recognized-note"),
  outputsTable: document.getElementById("outputs-table"),
  recognitionWeightsTable: document.getElementById("recognition-weights-table"),
};

const state = {
  samples: DEFAULT_PATTERNS.map(patternToSample),
  recognitionSample: null,
  weights: [],
  thresholds: [],
  protocol: [],
  trained: false,
};

function patternToSample(item) {
  const width = item.rows[0].length;
  const height = item.rows.length;
  return {
    name: item.name,
    classId: item.classId,
    width,
    height,
    pixels: item.rows.flatMap((row) => [...row].map((cell) => Number(cell))),
  };
}

function getConfig() {
  const width = Number(els.inputWidth.value);
  const height = Number(els.inputHeight.value);
  return {
    width,
    height,
    inputs: width * height,
    classes: Number(els.classCount.value),
    learningRate: Number(els.learningRate.value),
    maxEpochs: Number(els.maxEpochs.value),
    errorThreshold: Number(els.errorThreshold.value),
    shuffle: els.shuffle.checked,
    logEachSample: els.logEachSample.checked,
  };
}

function initModel(randomize = false) {
  const config = getConfig();
  state.weights = Array.from({ length: config.classes }, (_, classIndex) =>
    Array.from({ length: config.inputs }, (_, inputIndex) => {
      if (!randomize) return 0;
      const seed = Math.sin((classIndex + 1) * 97 + (inputIndex + 1) * 31) * 10000;
      return (seed - Math.floor(seed) - 0.5) * 0.2;
    }),
  );
  state.thresholds = Array.from({ length: config.classes }, () => 0);
  state.protocol = [];
  state.trained = false;
  renderAll();
}

function hardlim(value) {
  return value >= 0 ? 1 : 0;
}

function normalizeSample(sample, width, height) {
  const pixels = [];
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const sourceX = Math.floor((x / width) * sample.width);
      const sourceY = Math.floor((y / height) * sample.height);
      pixels.push(sample.pixels[sourceY * sample.width + sourceX] || 0);
    }
  }
  return { ...sample, width, height, pixels };
}

function predict(sample) {
  const config = getConfig();
  const normalized = normalizeSample(sample, config.width, config.height);
  const raw = state.weights.map((weights, classIndex) => {
    const sum = weights.reduce((acc, weight, index) => acc + weight * normalized.pixels[index], 0);
    return sum - state.thresholds[classIndex];
  });
  const activated = raw.map(hardlim);
  let bestClass = 0;
  raw.forEach((value, index) => {
    if (value > raw[bestClass]) bestClass = index;
  });
  return { normalized, raw, activated, bestClass };
}

function train() {
  const config = getConfig();
  if (state.samples.length < 2) {
    setStatus("Добавьте минимум два изображения для обучения.", "warn");
    return;
  }
  if (!state.samples.every((sample) => sample.classId < config.classes)) {
    setStatus("Есть образцы с классом, превышающим количество выходных нейронов.", "warn");
    return;
  }

  state.protocol = [];
  state.trained = false;
  if (state.weights.length !== config.classes || state.weights[0]?.length !== config.inputs) {
    initModel(false);
  }

  let completedEpoch = 0;
  for (let epoch = 1; epoch <= config.maxEpochs; epoch += 1) {
    completedEpoch = epoch;
    let errors = 0;
    let totalError = 0;
    let maxDelta = 0;
    const epochSamples = config.shuffle ? shuffleArray([...state.samples]) : [...state.samples];

    epochSamples.forEach((sample) => {
      const normalized = normalizeSample(sample, config.width, config.height);
      const result = predict(normalized);
      for (let classIndex = 0; classIndex < config.classes; classIndex += 1) {
        const target = classIndex === sample.classId ? 1 : 0;
        const error = target - result.activated[classIndex];
        totalError += Math.abs(error);
        if (error !== 0) {
          errors += 1;
          for (let i = 0; i < config.inputs; i += 1) {
            const delta = config.learningRate * error * normalized.pixels[i];
            state.weights[classIndex][i] += delta;
            maxDelta = Math.max(maxDelta, Math.abs(delta));
          }
          const thresholdDelta = -config.learningRate * error;
          state.thresholds[classIndex] += thresholdDelta;
          maxDelta = Math.max(maxDelta, Math.abs(thresholdDelta));
        }
      }

      if (config.logEachSample) {
        state.protocol.push(makeProtocolRow(epoch, sample.name, errors, totalError, maxDelta));
      }
    });

    state.protocol.push(makeProtocolRow(epoch, "итог эпохи", errors, totalError, maxDelta));
    if (totalError <= config.errorThreshold || errors === 0) break;
  }

  state.trained = true;
  const last = state.protocol[state.protocol.length - 1];
  setStatus(`Обучение завершено: эпоха ${completedEpoch}, ошибок ${last.errors}, E = ${last.totalError.toFixed(4)}.`, "success");
  renderAll();
}

function makeProtocolRow(epoch, stage, errors, totalError, maxDelta) {
  return {
    epoch,
    stage,
    errors,
    totalError,
    maxDelta,
    thresholds: [...state.thresholds],
    weights: state.weights.map((row) => [...row]),
  };
}

function shuffleArray(items) {
  for (let i = items.length - 1; i > 0; i -= 1) {
    const j = Math.floor(Math.random() * (i + 1));
    [items[i], items[j]] = [items[j], items[i]];
  }
  return items;
}

function setStatus(text, type) {
  els.trainStatus.textContent = text;
  els.trainStatus.className = `status ${type}`;
}

function renderAll() {
  renderSamples();
  renderWeights(els.weightsTable);
  renderWeights(els.recognitionWeightsTable);
  renderProtocol();
  renderRecognizeSelect();
  renderRecognition();
}

function renderSamples() {
  const config = getConfig();
  els.sampleSummary.textContent = `${state.samples.length} изображений, ${config.classes} класса, ${config.width}x${config.height} bitmap`;
  els.sampleGrid.innerHTML = "";
  state.samples.forEach((sample, index) => {
    const card = document.createElement("article");
    card.className = "sample-card";
    const normalized = normalizeSample(sample, config.width, config.height);
    card.append(pixelGrid(normalized));

    const name = document.createElement("strong");
    name.textContent = sample.name;
    card.append(name);

    const select = document.createElement("select");
    select.setAttribute("aria-label", `Класс для ${sample.name}`);
    for (let classId = 0; classId < config.classes; classId += 1) {
      const option = document.createElement("option");
      option.value = String(classId);
      option.textContent = `Класс ${classId}`;
      option.selected = sample.classId === classId;
      select.append(option);
    }
    select.addEventListener("change", () => {
      state.samples[index].classId = Number(select.value);
      renderRecognizeSelect();
    });
    card.append(select);
    els.sampleGrid.append(card);
  });
}

function pixelGrid(sample) {
  const grid = document.createElement("div");
  grid.className = "pixel-grid";
  grid.style.gridTemplateColumns = `repeat(${sample.width}, 1fr)`;
  sample.pixels.forEach((value) => {
    const pixel = document.createElement("span");
    pixel.className = value ? "pixel on" : "pixel";
    grid.append(pixel);
  });
  return grid;
}

function renderWeights(targetTable) {
  const config = getConfig();
  const header = ["<th>Параметр</th>"];
  for (let classIndex = 0; classIndex < config.classes; classIndex += 1) {
    header.push(`<th>Выход ${classIndex}</th>`);
  }
  const rows = [];
  for (let i = 0; i < config.inputs; i += 1) {
    rows.push(`<tr><td>w${i + 1}</td>${state.weights.map((row) => `<td>${formatNumber(row[i] || 0)}</td>`).join("")}</tr>`);
  }
  rows.push(`<tr><td>θ</td>${state.thresholds.map((value) => `<td>${formatNumber(value)}</td>`).join("")}</tr>`);
  targetTable.innerHTML = `<thead><tr>${header.join("")}</tr></thead><tbody>${rows.join("")}</tbody>`;
}

function renderProtocol() {
  if (state.protocol.length === 0) {
    els.protocolTable.innerHTML = "<tbody><tr><td>Протокол появится после обучения.</td></tr></tbody>";
    return;
  }
  const rows = state.protocol.slice(-300).map((row) => `
    <tr>
      <td>${row.epoch}</td>
      <td>${row.stage}</td>
      <td>${row.errors}</td>
      <td>${row.totalError.toFixed(4)}</td>
      <td>${row.maxDelta.toFixed(4)}</td>
      <td>${row.thresholds.map(formatNumber).join("; ")}</td>
      <td>${row.weights.map((weights, index) => `Y${index}: ${weights.map(formatNumber).join(" ")}`).join(" | ")}</td>
    </tr>
  `);
  els.protocolTable.innerHTML = `
    <thead>
      <tr>
        <th>Эпоха</th><th>Итерация</th><th>Ошибок</th><th>E</th><th>max |Δw|</th><th>θ</th><th>Веса W</th>
      </tr>
    </thead>
    <tbody>${rows.join("")}</tbody>
  `;
}

function renderRecognizeSelect() {
  els.recognizeSelect.innerHTML = "";
  state.samples.forEach((sample, index) => {
    const option = document.createElement("option");
    option.value = String(index);
    option.textContent = `${sample.name} | класс ${sample.classId}`;
    els.recognizeSelect.append(option);
  });
  if (!state.recognitionSample && state.samples[0]) {
    state.recognitionSample = state.samples[0];
  }
}

function renderRecognition() {
  const sample = state.recognitionSample || state.samples[Number(els.recognizeSelect.value)] || state.samples[0];
  if (!sample) return;
  const result = predict(sample);
  els.recognitionPreview.innerHTML = "";
  els.recognitionPreview.append(pixelGrid(result.normalized));
  els.inputVector.innerHTML = result.normalized.pixels.map((value, index) => `<span title="x${index + 1}">${value}</span>`).join("");

  els.recognizedClass.textContent = state.trained ? String(result.bestClass) : "-";
  els.recognizedNote.textContent = state.trained
    ? `Максимальный net: ${result.raw[result.bestClass].toFixed(4)}`
    : "Сначала обучите персептрон";
  renderOutputs(result);
}

function renderOutputs(result) {
  const rows = result.raw.map((raw, index) => `
    <tr>
      <td>Выход ${index}</td>
      <td>${raw.toFixed(4)}</td>
      <td>${result.activated[index]}</td>
    </tr>
  `);
  els.outputsTable.innerHTML = `
    <thead><tr><th>Нейрон</th><th>net = W·x - θ</th><th>hardlim</th></tr></thead>
    <tbody>${rows.join("")}</tbody>
  `;
}

function formatNumber(value) {
  return Number(value || 0).toFixed(3);
}

function protocolToCsv() {
  const header = "epoch;iteration;errors;totalError;maxDelta;thresholds;weights";
  const lines = state.protocol.map((row) => [
    row.epoch,
    row.stage,
    row.errors,
    row.totalError.toFixed(4),
    row.maxDelta.toFixed(4),
    row.thresholds.map(formatNumber).join(" "),
    row.weights.map((weights) => weights.map(formatNumber).join(" ")).join(" | "),
  ].join(";"));
  return [header, ...lines].join("\n");
}

async function handleTrainingFiles(files) {
  const parsed = await Promise.all([...files].map(fileToSample));
  state.samples.push(...parsed);
  state.recognitionSample = state.samples[0] || null;
  state.trained = false;
  renderAll();
}

async function fileToSample(file) {
  const buffer = await file.arrayBuffer();
  const bitmap = parseBmp(buffer);
  return {
    name: file.name,
    classId: guessClass(file.name),
    width: bitmap.width,
    height: bitmap.height,
    pixels: bitmap.pixels,
  };
}

function guessClass(name) {
  const match = name.match(/(?:class|klass|класс|digit|number|num|^)(\d)/i);
  const config = getConfig();
  return match ? Math.min(Number(match[1]), config.classes - 1) : 0;
}

function parseBmp(buffer) {
  const view = new DataView(buffer);
  if (view.getUint16(0, true) !== 0x4d42) {
    throw new Error("Файл не является BMP.");
  }
  const offset = view.getUint32(10, true);
  const dibSize = view.getUint32(14, true);
  const width = view.getInt32(18, true);
  const rawHeight = view.getInt32(22, true);
  const height = Math.abs(rawHeight);
  const topDown = rawHeight < 0;
  const bpp = view.getUint16(28, true);
  const compression = view.getUint32(30, true);
  if (dibSize < 40 || compression !== 0) {
    throw new Error("Поддерживаются только несжатые BMP.");
  }
  const pixels = [];
  const rowSize = Math.floor((bpp * width + 31) / 32) * 4;
  const paletteOffset = 14 + dibSize;
  const palette = [];
  if (bpp <= 8) {
    const colors = view.getUint32(46, true) || 2 ** bpp;
    for (let i = 0; i < colors; i += 1) {
      const base = paletteOffset + i * 4;
      palette.push([view.getUint8(base + 2), view.getUint8(base + 1), view.getUint8(base)]);
    }
  }

  for (let y = 0; y < height; y += 1) {
    const sourceY = topDown ? y : height - 1 - y;
    const row = offset + sourceY * rowSize;
    for (let x = 0; x < width; x += 1) {
      let r = 255;
      let g = 255;
      let b = 255;
      if (bpp === 1) {
        const byte = view.getUint8(row + Math.floor(x / 8));
        const bit = 7 - (x % 8);
        const index = (byte >> bit) & 1;
        [r, g, b] = palette[index] || (index ? [0, 0, 0] : [255, 255, 255]);
      } else if (bpp === 8) {
        const index = view.getUint8(row + x);
        [r, g, b] = palette[index] || [index, index, index];
      } else if (bpp === 24) {
        const base = row + x * 3;
        b = view.getUint8(base);
        g = view.getUint8(base + 1);
        r = view.getUint8(base + 2);
      } else if (bpp === 32) {
        const base = row + x * 4;
        b = view.getUint8(base);
        g = view.getUint8(base + 1);
        r = view.getUint8(base + 2);
      } else {
        throw new Error(`Глубина ${bpp} бит/пиксель не поддерживается.`);
      }
      const brightness = (r + g + b) / 3;
      pixels.push(brightness < 128 ? 1 : 0);
    }
  }
  return { width, height, pixels };
}

async function loadDemoFromSamples() {
  try {
    const response = await fetch("./samples/manifest.json");
    const manifest = await response.json();
    const loaded = [];
    for (const item of manifest.files) {
      const fileResponse = await fetch(`./samples/${item.file}`);
      const bitmap = parseBmp(await fileResponse.arrayBuffer());
      loaded.push({
        name: item.file,
        classId: item.classId,
        width: bitmap.width,
        height: bitmap.height,
        pixels: bitmap.pixels,
      });
    }
    state.samples = loaded;
    state.recognitionSample = state.samples[0] || null;
    state.trained = false;
    initModel(false);
    setStatus("Демо-выборка из папки samples загружена.", "success");
  } catch (error) {
    setStatus(`Не удалось загрузить samples через fetch. Откройте проект через локальный сервер или выберите BMP вручную. ${error.message}`, "warn");
  }
}

els.tabs.forEach((tab) => {
  tab.addEventListener("click", () => {
    els.tabs.forEach((item) => item.classList.remove("active"));
    els.views.forEach((view) => view.classList.remove("active"));
    tab.classList.add("active");
    document.getElementById(`${tab.dataset.view}-view`).classList.add("active");
    renderRecognition();
  });
});

[els.inputWidth, els.inputHeight, els.classCount].forEach((input) => {
  input.addEventListener("change", () => {
    els.inputCount.value = String(Number(els.inputWidth.value) * Number(els.inputHeight.value));
    initModel(false);
  });
});

els.trainInput.addEventListener("change", (event) => {
  handleTrainingFiles(event.target.files).catch((error) => setStatus(error.message, "warn"));
});
els.recognizeInput.addEventListener("change", async (event) => {
  const [file] = event.target.files;
  if (!file) return;
  try {
    state.recognitionSample = await fileToSample(file);
    renderRecognition();
  } catch (error) {
    setStatus(error.message, "warn");
  }
});
els.loadDemo.addEventListener("click", loadDemoFromSamples);
els.trainButton.addEventListener("click", train);
els.resetModel.addEventListener("click", () => initModel(false));
els.recognizeSelect.addEventListener("change", () => {
  state.recognitionSample = state.samples[Number(els.recognizeSelect.value)];
  renderRecognition();
});
els.copyProtocol.addEventListener("click", async () => {
  await navigator.clipboard.writeText(protocolToCsv());
  els.copyProtocol.textContent = "CSV скопирован";
  setTimeout(() => {
    els.copyProtocol.textContent = "Скопировать CSV";
  }, 1400);
});

initModel(false);
