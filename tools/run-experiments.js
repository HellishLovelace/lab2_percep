const fs = require("fs");
const path = require("path");

const samplesDir = path.join(__dirname, "..", "samples");
const manifest = JSON.parse(fs.readFileSync(path.join(samplesDir, "manifest.json"), "utf8"));
const baseSamples = manifest.files.map((item) => ({
  name: item.file,
  classId: item.classId,
  ...parseBmp(fs.readFileSync(path.join(samplesDir, item.file))),
}));

const experiments = [
  { id: 1, rate: 0.1, threshold: 0, maxEpochs: 1000, mutate: (items) => items },
  { id: 2, rate: 0.05, threshold: 0, maxEpochs: 1000, mutate: (items) => items },
  { id: 3, rate: 0.3, threshold: 0, maxEpochs: 1000, mutate: (items) => items },
  { id: 4, rate: 0.1, threshold: 0, maxEpochs: 1000, mutate: addNoisyOne },
  { id: 5, rate: 0.1, threshold: 0, maxEpochs: 1000, mutate: addContradiction },
  { id: 6, rate: 0.1, threshold: 4, maxEpochs: 1000, mutate: (items) => items },
];

console.log("id;eta;threshold;epochs;finalError;mistakes;accuracy");
for (const experiment of experiments) {
  const samples = experiment.mutate(cloneSamples(baseSamples));
  const result = train(samples, {
    inputs: manifest.width * manifest.height,
    classes: 2,
    learningRate: experiment.rate,
    maxEpochs: experiment.maxEpochs,
    errorThreshold: experiment.threshold,
  });
  const accuracy = evaluate(samples, result.weights, result.thresholds);
  console.log([
    experiment.id,
    experiment.rate,
    experiment.threshold,
    result.epochs,
    result.finalError,
    samples.length - accuracy.correct,
    `${accuracy.correct}/${samples.length}`,
  ].join(";"));
}

function train(samples, config) {
  const weights = Array.from({ length: config.classes }, () => Array(config.inputs).fill(0));
  const thresholds = Array(config.classes).fill(0);
  let epochs = 0;
  let finalError = 0;

  for (let epoch = 1; epoch <= config.maxEpochs; epoch += 1) {
    epochs = epoch;
    finalError = 0;
    for (const sample of samples) {
      const result = predict(sample, weights, thresholds);
      for (let classIndex = 0; classIndex < config.classes; classIndex += 1) {
        const target = classIndex === sample.classId ? 1 : 0;
        const error = target - result.activated[classIndex];
        finalError += Math.abs(error);
        if (error !== 0) {
          sample.pixels.forEach((pixel, inputIndex) => {
            weights[classIndex][inputIndex] += config.learningRate * error * pixel;
          });
          thresholds[classIndex] -= config.learningRate * error;
        }
      }
    }
    if (finalError <= config.errorThreshold) break;
  }

  return { weights, thresholds, epochs, finalError };
}

function predict(sample, weights, thresholds) {
  const raw = weights.map((row, classIndex) =>
    row.reduce((sum, weight, inputIndex) => sum + weight * sample.pixels[inputIndex], 0) - thresholds[classIndex],
  );
  const activated = raw.map((value) => (value >= 0 ? 1 : 0));
  let bestClass = 0;
  raw.forEach((value, index) => {
    if (value > raw[bestClass]) bestClass = index;
  });
  return { raw, activated, bestClass };
}

function evaluate(samples, weights, thresholds) {
  return samples.reduce((acc, sample) => {
    const result = predict(sample, weights, thresholds);
    return { correct: acc.correct + Number(result.bestClass === sample.classId) };
  }, { correct: 0 });
}

function addNoisyOne(samples) {
  const noisy = cloneSamples(samples).find((sample) => sample.name.includes("one_01"));
  noisy.name = "class1_noisy_one.bmp";
  noisy.pixels[0] = 1;
  noisy.pixels[3] = 1;
  noisy.pixels[10] = 1;
  noisy.pixels[23] = 1;
  samples.push(noisy);
  return samples;
}

function addContradiction(samples) {
  const duplicate = cloneSamples(samples).find((sample) => sample.name.includes("zero_02"));
  duplicate.name = "contradiction_zero_as_one.bmp";
  duplicate.classId = 1;
  samples.push(duplicate);
  return samples;
}

function cloneSamples(samples) {
  return samples.map((sample) => ({ ...sample, pixels: [...sample.pixels] }));
}

function parseBmp(buffer) {
  const offset = buffer.readUInt32LE(10);
  const width = buffer.readInt32LE(18);
  const height = Math.abs(buffer.readInt32LE(22));
  const bpp = buffer.readUInt16LE(28);
  const rowSize = Math.floor((bpp * width + 31) / 32) * 4;
  const pixels = [];
  if (bpp !== 24) throw new Error("Only 24-bit BMP samples are expected.");

  for (let y = 0; y < height; y += 1) {
    const sourceY = height - 1 - y;
    const row = offset + sourceY * rowSize;
    for (let x = 0; x < width; x += 1) {
      const base = row + x * 3;
      const brightness = (buffer[base] + buffer[base + 1] + buffer[base + 2]) / 3;
      pixels.push(brightness < 128 ? 1 : 0);
    }
  }
  return { width, height, pixels };
}
