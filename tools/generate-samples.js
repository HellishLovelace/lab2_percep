const fs = require("fs");
const path = require("path");

const samples = [
  { file: "class0_zero_01.bmp", classId: 0, rows: ["01110", "10001", "10011", "10101", "11001", "10001", "01110"] },
  { file: "class0_zero_02.bmp", classId: 0, rows: ["01110", "10001", "10001", "10101", "10001", "10001", "01110"] },
  { file: "class0_zero_03.bmp", classId: 0, rows: ["11110", "10001", "10001", "10001", "10001", "10001", "11110"] },
  { file: "class0_zero_04.bmp", classId: 0, rows: ["01110", "11001", "10001", "10001", "10001", "10011", "01110"] },
  { file: "class0_zero_05.bmp", classId: 0, rows: ["01110", "10001", "11001", "10101", "10011", "10001", "01110"] },
  { file: "class0_zero_06.bmp", classId: 0, rows: ["11111", "10001", "10001", "10001", "10001", "10001", "11111"] },
  { file: "class1_one_01.bmp", classId: 1, rows: ["00100", "01100", "00100", "00100", "00100", "00100", "01110"] },
  { file: "class1_one_02.bmp", classId: 1, rows: ["00100", "01100", "10100", "00100", "00100", "00100", "11111"] },
  { file: "class1_one_03.bmp", classId: 1, rows: ["00010", "00110", "01010", "00010", "00010", "00010", "01110"] },
  { file: "class1_one_04.bmp", classId: 1, rows: ["00100", "01100", "00100", "00100", "00100", "01100", "11110"] },
  { file: "class1_one_05.bmp", classId: 1, rows: ["00100", "01100", "00100", "00100", "10100", "00100", "11111"] },
  { file: "class1_one_06.bmp", classId: 1, rows: ["00010", "00110", "00010", "00010", "00010", "00010", "00111"] },
];

const outDir = path.join(__dirname, "..", "samples");
fs.mkdirSync(outDir, { recursive: true });

for (const sample of samples) {
  fs.writeFileSync(path.join(outDir, sample.file), makeBmp(sample.rows));
}

fs.writeFileSync(
  path.join(outDir, "manifest.json"),
  JSON.stringify({ width: 5, height: 7, files: samples.map(({ file, classId }) => ({ file, classId })) }, null, 2),
);

function makeBmp(rows) {
  const width = rows[0].length;
  const height = rows.length;
  const rowSize = Math.floor((24 * width + 31) / 32) * 4;
  const pixelBytes = rowSize * height;
  const fileSize = 54 + pixelBytes;
  const buffer = Buffer.alloc(fileSize);

  buffer.write("BM", 0, "ascii");
  buffer.writeUInt32LE(fileSize, 2);
  buffer.writeUInt32LE(54, 10);
  buffer.writeUInt32LE(40, 14);
  buffer.writeInt32LE(width, 18);
  buffer.writeInt32LE(height, 22);
  buffer.writeUInt16LE(1, 26);
  buffer.writeUInt16LE(24, 28);
  buffer.writeUInt32LE(0, 30);
  buffer.writeUInt32LE(pixelBytes, 34);
  buffer.writeInt32LE(2835, 38);
  buffer.writeInt32LE(2835, 42);

  for (let y = 0; y < height; y += 1) {
    const sourceRow = rows[height - 1 - y];
    const rowOffset = 54 + y * rowSize;
    for (let x = 0; x < width; x += 1) {
      const value = sourceRow[x] === "1" ? 0 : 255;
      const offset = rowOffset + x * 3;
      buffer[offset] = value;
      buffer[offset + 1] = value;
      buffer[offset + 2] = value;
    }
  }
  return buffer;
}

console.log(`Generated ${samples.length} BMP files in ${outDir}`);
