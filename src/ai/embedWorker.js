// Runs the text half of CLIP in the browser, off the main thread, with transformers.js
// (ONNX Runtime Web). The model is downloaded the first time a phrase is typed.
//
// Messages in (from embedClient.js), each with an id:  config, text.
// Messages out:  { id, ok, vec } or { id, ok: false, error } as the answer to one message,
// and { type: 'progress', part, loaded, total } while a download is running.
//
// Import maps do not apply inside workers, so the library is imported by full URL.

import { AutoTokenizer, CLIPTextModelWithProjection } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js';

let modelName = 'Xenova/clip-vit-base-patch32';
// Half-precision weights reproduce the offline PyTorch vectors (cosine 1.000 for text).
// The 8-bit weights are half the download but only reach about 0.93 in the browser,
// so they are offered as an opt-in "lite" mode (?lite in the URL) rather than the default.
let weightType = 'fp16';
const DEVICE = 'wasm';
let text = null;      // Promise<{ tokenizer, model }>, once the model has been asked for

/**
 * Make the function that the library calls while it downloads the files of the model.
 * It adds up all files and reports the total to the page.
 */
function progressReporter() {
  const files = new Map();      // file name -> [bytes loaded, bytes in all]
  // the library calls this for every piece of a file that arrives
  function report(event) {
    if (event.status !== 'progress' || !event.total) return;
    files.set(event.file, [event.loaded, event.total]);
    let loaded = 0;
    let total = 0;
    for (const [fileLoaded, fileTotal] of files.values()) {
      loaded += fileLoaded;
      total += fileTotal;
    }
    self.postMessage({ type: 'progress', loaded, total });
  }
  return report;
}

/** The model. The download starts on the first call; later calls get the same promise. */
function loadText() {
  if (!text) text = downloadText();
  return text;
}

/** Download the tokenizer and the text half of the model. */
async function downloadText() {
  const progress_callback = progressReporter();
  const tokenizer = await AutoTokenizer.from_pretrained(modelName, { progress_callback });
  const model = await CLIPTextModelWithProjection.from_pretrained(modelName, { dtype: weightType, device: DEVICE, progress_callback });
  return { tokenizer, model };
}

/** A copy of the vector scaled to length 1 (L2-normalised): every number is divided by the length. */
function unit(vector) {
  let length = 0;
  for (let i = 0; i < vector.length; i++) length += vector[i] * vector[i];
  length = Math.sqrt(length) || 1;
  const out = new Float32Array(vector.length);
  for (let i = 0; i < vector.length; i++) out[i] = vector[i] / length;
  return out;
}

// Same recipe as pipeline/common.py clip_text(): embed every template, L2-normalise each,
// average, L2-normalise again.
async function embedText(query, templates) {
  const { tokenizer, model } = await loadText();
  // a template is a sentence with a gap, such as "a photo of {}"; the phrase goes into the gap
  const sentences = templates.map((template) => template.replace('{}', query));
  const inputs = tokenizer(sentences, { padding: true, truncation: true });
  const { text_embeds } = await model(inputs);
  const [rowCount, dim] = text_embeds.dims;       // one row of `dim` numbers per sentence
  const sum = new Float32Array(dim);
  for (let r = 0; r < rowCount; r++) {
    const row = unit(text_embeds.data.subarray(r * dim, (r + 1) * dim));
    for (let i = 0; i < dim; i++) sum[i] += row[i];
  }
  // the sum points the same way as the average, so scaling it to length 1 gives the same result
  return unit(sum);
}

/** Answer one message from the page. */
async function handleMessage(event) {
  const data = event.data;
  const { id, type } = data;
  try {
    if (type === 'config') {
      modelName = data.model;
      weightType = data.dtype ?? weightType;
      self.postMessage({ id, ok: true });
      return;
    }
    const vec = await embedText(data.query, data.templates);
    // the vector's memory is handed over to the page, not copied
    self.postMessage({ id, ok: true, vec }, [vec.buffer]);
  } catch (err) {
    self.postMessage({ id, ok: false, error: String(err?.message ?? err) });
  }
}

self.onmessage = handleMessage;
