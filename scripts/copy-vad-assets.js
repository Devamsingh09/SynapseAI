/**
 * Copies the voice activity detection files (Silero model, audio worklet and
 * ONNX runtime) from node_modules to public/vad, so the app serves them from
 * its own origin instead of a CDN. Runs before `npm start` and `npm run build`.
 */
const fs = require("fs");
const path = require("path");

const root = path.join(__dirname, "..");
const out = path.join(root, "public", "vad");
const vad = path.join(root, "node_modules", "@ricky0123", "vad-web");
const ort = path.join(root, "node_modules", "onnxruntime-web", "dist");

const files = [
  path.join(vad, "dist", "bundle.min.js"),
  path.join(vad, "dist", "vad.worklet.bundle.min.js"),
  path.join(vad, "dist", "silero_vad_v5.onnx"),
  path.join(ort, "ort.wasm.min.js"),
  path.join(ort, "ort-wasm-simd-threaded.mjs"),
  path.join(ort, "ort-wasm-simd-threaded.wasm"),
];

fs.mkdirSync(out, { recursive: true });
for (const file of files) fs.copyFileSync(file, path.join(out, path.basename(file)));
console.log(`Voice detection files copied to public/vad (${files.length} files)`);
