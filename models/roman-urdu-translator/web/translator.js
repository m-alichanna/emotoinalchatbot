/**
 * Greedy decoding in the browser, over the two ONNX graphs.
 *
 * This is a direct port of scripts/check_onnx.py, which is itself checked
 * against the PyTorch model. If the two ever disagree, that script is right
 * and this one is wrong.
 *
 * The encoder runs once per sentence; the decoder runs once per generated
 * token, re-reading the whole prefix each time. There is no KV cache — the
 * exported decoder takes the full prefix and returns only the last
 * position's logits, so a cache would mean a third graph and a lot more
 * plumbing for a model that answers in well under a second as it stands.
 */

import { Tokenizer } from "./tokenizer.js";
import { Transliterator } from "./urdu.js";

const ORT_VERSION = "1.23.2";
const ORT_URL = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/ort.min.js`;
const ORT_WASM = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;

/**
 * Which way to translate, when the reader has not said.
 *
 * A port of detect_target_language() in translate.py: strip the punctuation
 * a word can be wrapped in, lowercase, and if any word is a Roman Urdu
 * marker then the input is Roman Urdu and the target is English.
 *
 * The word list itself comes from meta.json, generated at export time from
 * the Python set. Transcribing it by hand produced a list 68 words short
 * with 29 invented entries, which sent sentences the wrong way without ever
 * looking like a bug.
 */
export function detectTarget(sentence, markers) {
  const words = sentence
    .split(/\s+/)
    .map((w) => w.replace(/^[.,!?;:"'()]+|[.,!?;:"'()]+$/g, "").toLowerCase())
    .filter(Boolean);
  for (const w of words) if (markers.has(w)) return "en";
  return "ur";
}

/** Load the ORT global from the CDN. It ships as a classic script, not a module. */
function loadOrt() {
  if (window.ort) return Promise.resolve(window.ort);
  return new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = ORT_URL;
    script.onload = () => (window.ort ? resolve(window.ort) : reject(new Error("ort did not register")));
    script.onerror = () => reject(new Error("could not load onnxruntime-web"));
    document.head.appendChild(script);
  });
}

/**
 * Fetch with byte-level progress.
 *
 * A plain await fetch() would leave the page silent for 80 MB, which reads
 * as broken rather than as loading. Streaming the body lets the caller show
 * real progress, and Content-Length is present on both model files.
 */
async function fetchWithProgress(url, onProgress) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);

  const total = Number(response.headers.get("content-length")) || 0;
  if (!response.body || !total) return response.arrayBuffer();

  const reader = response.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    onProgress(received, total);
  }

  const out = new Uint8Array(received);
  let at = 0;
  for (const chunk of chunks) {
    out.set(chunk, at);
    at += chunk.length;
  }
  return out.buffer;
}

export class Translator {
  constructor(ort, encoder, decoder, tokenizer, meta, urdu) {
    this.ort = ort;
    this.encoder = encoder;
    this.decoder = decoder;
    this.tokenizer = tokenizer;
    this.meta = meta;
    this.urdu = urdu;
    this.markers = new Set(meta.roman_urdu_markers || []);
  }

  static async load({ base = "model", onProgress = () => {} } = {}) {
    const ort = await loadOrt();
    ort.env.wasm.wasmPaths = ORT_WASM;
    // Threads need cross-origin isolation, which a static host generally does
    // not send. Ask for a sensible number and let ORT fall back to one.
    ort.env.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 1);
    ort.env.logLevel = "error";

    const [meta, tokenizer, urdu] = await Promise.all([
      fetch(`${base}/meta.json`).then((r) => r.json()),
      Tokenizer.load(`${base}/tokenizer.json`),
      Transliterator.load(base),
    ]);

    // Sequential rather than parallel: two concurrent large downloads make
    // the progress bar jump around and compete for the same bandwidth.
    const files = [
      ["encoder", `${base}/encoder.int8.onnx`],
      ["decoder", `${base}/decoder.int8.onnx`],
    ];
    const buffers = {};
    for (const [name, url] of files) {
      buffers[name] = await fetchWithProgress(url, (received, total) =>
        onProgress({ name, received, total }),
      );
    }

    const options = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
    const encoder = await ort.InferenceSession.create(buffers.encoder, options);
    const decoder = await ort.InferenceSession.create(buffers.decoder, options);

    return new Translator(ort, encoder, decoder, tokenizer, meta, urdu);
  }

  /** int64 tensors need BigInt64Array; ORT will not widen a Int32Array for you. */
  int64(values, dims) {
    return new this.ort.Tensor("int64", BigInt64Array.from(values, BigInt), dims);
  }

  async translate(sentence, to = "auto", { onToken } = {}) {
    let text = sentence.trim();
    if (!text) return "";

    // Arabic-script Urdu is romanised first: the model only ever saw Roman
    // Urdu, so the raw script is out of distribution. Romanising also settles
    // the direction, since script Urdu can only be going to English.
    if (this.urdu && this.urdu.hasUrdu(text)) {
      text = this.urdu.romanise(text);
      if (to === "auto") to = "en";
    }
    if (to === "auto") to = detectTarget(text, this.markers);

    const meta = this.meta;
    const tag = meta.direction_tokens[to === "en" ? "[2EN]" : "[2UR]"];

    const ids = this.tokenizer.encode(text).slice(0, meta.seq_len - 2);
    const src = [tag, ...ids, meta.eos];
    const srcLen = src.length;

    const srcTensor = this.int64(src, [1, srcLen]);
    const srcMask = this.int64(new Array(srcLen).fill(1), [1, 1, 1, srcLen]);

    const { memory } = await this.encoder.run({ src_ids: srcTensor, src_mask: srcMask });

    const out = [meta.sos];
    const limit = Math.min(meta.seq_len, srcLen + meta.max_new_tokens);

    for (let step = 0; step < limit; step++) {
      const n = out.length;

      // Causal mask, lower-triangular: position i may attend to 0..i.
      const mask = new Array(n * n).fill(0);
      for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) mask[i * n + j] = 1;

      const { logits } = await this.decoder.run({
        memory,
        src_mask: srcMask,
        tgt_ids: this.int64(out, [1, n]),
        tgt_mask: this.int64(mask, [1, 1, n, n]),
      });

      const data = logits.data;
      let best = 0;
      for (let i = 1; i < data.length; i++) if (data[i] > data[best]) best = i;

      if (best === meta.eos) break;
      out.push(best);
      // Lets the caller stream the sentence as it forms rather than waiting.
      if (onToken) onToken(this.tokenizer.decode(out.slice(1)).trimStart());
    }

    return this.tokenizer.decode(out.slice(1)).trimStart();
  }
}
