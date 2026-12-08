// A "trace" is everything recorded from one run of the language model over a few
// sentences (see pipeline/llm_trace.py): how much every token changed from layer to layer,
// cosine similarities computed in the full hidden dimension, attention weights, the
// logit-lens read-out, and 3D positions in one shared projection (used by the Space view).
// This module only decodes and indexes that file; it never invents or adjusts values.
//
// How the numbers are stored: every array in the file is one long flat list. A value that
// belongs to (layer, token) sits at index layer * N + token, where N is the number of
// tokens. Arrays with more parts per entry (a top-K list, a row of cosines) continue the
// same way: multiply by the size of the next part and add the next index.

const TRACE_FORMAT = 2;                // the file version this code reads
const HEADER_BYTES = 4;                // the file starts with a 4-byte number: the length of the JSON part
const ALIGNMENT = 8;                   // the arrays start at a multiple of 8 bytes
const COSINE_SCALE = 32767;            // a cosine is stored as a whole number: cosine * 32767
const ATTENTION_SCALE = 255;           // an attention weight is stored as a whole number: weight * 255

// The number types an array in the file can have.
const ARRAY_TYPES = { float32: Float32Array, int16: Int16Array, uint16: Uint16Array, uint8: Uint8Array };

/**
 * Read a trace file. Its layout: 4 bytes with the length of a JSON text, the JSON text
 * itself (the "meta" part: the sentences, the sizes, and where every array is), padding
 * up to a multiple of 8 bytes, then the arrays as raw numbers.
 */
export function parseTrace(buffer) {
  const view = new DataView(buffer);
  const jsonLength = view.getUint32(0, true);
  const jsonBytes = new Uint8Array(buffer, HEADER_BYTES, jsonLength);
  const meta = JSON.parse(new TextDecoder().decode(jsonBytes));
  if (meta.format !== TRACE_FORMAT) {
    throw new Error('This trace file is from an older version: rebuild it with pipeline/build_llm.py');
  }

  // round the start of the arrays up to the next multiple of 8
  let dataStart = HEADER_BYTES + jsonLength;
  dataStart += (ALIGNMENT - (dataStart % ALIGNMENT)) % ALIGNMENT;

  // the arrays are not copied: each one is a typed view on its part of the file
  const arrays = {};
  for (const [name, info] of Object.entries(meta.arrays)) {
    const ArrayType = ARRAY_TYPES[info.dtype];
    if (!ArrayType) throw new Error(`Unsupported array type ${info.dtype}`);
    arrays[name] = new ArrayType(buffer, dataStart + info.offset, elementCount(info.shape));
  }
  return new Trace(meta, arrays);
}

/** How many numbers an array of this shape holds: all its sizes multiplied together. */
function elementCount(shape) {
  let count = 1;
  for (const size of shape) {
    count *= size;
  }
  return count;
}

/** Sorting order for nearest(): the most similar entry first. */
function mostSimilarFirst(first, second) {
  return second.s - first.s;
}

export class Trace {
  constructor(meta, arrays) {
    this.meta = meta;
    this.arrays = arrays;
    this.L = meta.nLayers;            // transformer layers; states are indexed 0..L (0 = embeddings)
    this.H = meta.nHeads;             // attention heads in every layer
    this.N = meta.count;              // tokens, over all sentences
    this.K = meta.topK;               // next-token guesses stored per token per layer
    this.radius = meta.radius;        // size of the 3D projection (used by the Space view)

    // one flat list of tokens across all sentences
    this.tokens = [];
    for (let sentenceIndex = 0; sentenceIndex < meta.sentences.length; sentenceIndex++) {
      const sentence = meta.sentences[sentenceIndex];
      for (let pos = 0; pos < sentence.tokens.length; pos++) {
        this.tokens.push({
          index: sentence.start + pos,
          text: sentence.tokens[pos],
          id: sentence.ids[pos],
          sentence: sentenceIndex,
          pos,
          last: pos === sentence.tokens.length - 1,
        });
      }
    }
  }

  /** The recorded data of one sentence: { text, tokens, ids, start, ... }. */
  sentence(sentenceIndex) {
    return this.meta.sentences[sentenceIndex];
  }

  /** The xyz positions of every token on every layer. mode: 'centred' (each layer centred and scaled) or 'raw'. */
  positions(mode) {
    if (mode === 'raw') return this.arrays.posRaw;
    return this.arrays.posCentred;
  }

  /** Length of a token's state vector at a layer. */
  norm(layer, tokenIndex) {
    return this.arrays.norms[layer * this.N + tokenIndex];
  }

  /**
   * How much a token changed between layer - 1 and layer: 1 - cosine of the two states in the
   * full hidden dimension. Layer 0 is the input and has nothing below it, so it returns 0.
   */
  change(layer, tokenIndex) {
    if (layer < 1) return 0;
    // the file has no row for layer 0, so the row of `layer` is number layer - 1
    return this.arrays.change[(layer - 1) * this.N + tokenIndex];
  }

  /**
   * The same change as an angle in degrees: how far the state's direction turned.
   * The cosine of the angle between the two states is 1 - change, so the angle is its
   * arc cosine. The cosine is kept inside -1..1 first, because rounding can push it just outside.
   */
  turn(layer, tokenIndex) {
    const cosine = 1 - this.change(layer, tokenIndex);
    const safeCosine = Math.min(1, Math.max(-1, cosine));
    return Math.acos(safeCosine) * 180 / Math.PI;
  }

  /**
   * Top of the one linear scale used to draw `turn` (degrees): the largest turn on floors
   * 2 and up, first tokens of sentences left out. Floor 1 turns more than that for every
   * token (checked in pipeline/check_llm.py), so floor 1 is drawn at full.
   */
  get turnScale() {
    return this.meta.change.laterMaxDeg;
  }

  /**
   * How much a token changed on its way up to `layer`, as a share of that scale:
   * 0 = not at all, 1 = the full scale or more. Floor 0 is the input: nothing is below it.
   */
  changeShare(layer, tokenIndex) {
    if (layer < 1) return 0;
    return Math.min(1, this.turn(layer, tokenIndex) / this.turnScale);
  }

  /** Set when sentence 0 is sentence 1 re-run with one attention head switched off: { layer, head, before, after, beforeNow }. */
  get intervention() {
    return this.meta.intervention ?? null;
  }

  /** Guided reading of the example: [{ layer, sentence, pos, text, head? }] (may be empty). */
  get story() {
    return this.meta.story ?? [];
  }

  /** One line shown above the tower, e.g. "What word comes next?" ('' if the trace has none). */
  get question() {
    return this.meta.question ?? '';
  }

  /**
   * The model's real next word after a sentence and the floor where it appears:
   * { floor, text, p }. From `floor` up, the top guess read off the last token is `text`
   * on every floor. Computed by the pipeline (llm_trace.answer_floor) and checked there.
   */
  answer(sentenceIndex) {
    return this.meta.sentences[sentenceIndex]?.answer ?? null;
  }

  /** Index of the token at position `pos` of a sentence. */
  at(sentenceIndex, pos) {
    return this.meta.sentences[sentenceIndex].start + pos;
  }

  /** The last token of a sentence: the one whose next word the model is about to predict. */
  lastOf(sentenceIndex) {
    const sentence = this.meta.sentences[sentenceIndex];
    return sentence.start + sentence.tokens.length - 1;
  }

  /**
   * Mean state length at a layer, over the tokens that are not first in their sentence
   * (the first position is an outlier and would pull the mean up).
   */
  meanNorm(layer) {
    let sum = 0;
    let count = 0;
    for (const token of this.tokens) {
      if (token.pos > 0) {
        sum += this.norm(layer, token.index);
        count++;
      }
    }
    if (count === 0) return this.norm(layer, 0);
    return sum / count;
  }

  /**
   * Cosine similarity of two tokens at a layer: 1 = their states point the same way,
   * 0 = nothing in common. The pipeline computed it from the full hidden dimension and
   * stored it as a whole number, so here it is only looked up and scaled back.
   * `centred` picks the version where the mean state of the layer was subtracted first.
   */
  cos(layer, tokenA, tokenB, centred = false) {
    const stored = centred ? this.arrays.cosCentred : this.arrays.cosRaw;
    return stored[(layer * this.N + tokenA) * this.N + tokenB] / COSINE_SCALE;
  }

  /** Other tokens most similar to a token at this layer: [{ i, s }] (index, cosine), best first. */
  nearest(layer, tokenIndex, howMany = 6, centred = false) {
    const others = [];
    for (let other = 0; other < this.N; other++) {
      if (other !== tokenIndex) {
        others.push({ i: other, s: this.cos(layer, tokenIndex, other, centred) });
      }
    }
    others.sort(mostSimilarFirst);
    return others.slice(0, howMany);
  }

  /** Other occurrences of the same token id (in any sentence), as token indices. */
  twins(tokenIndex) {
    const id = this.tokens[tokenIndex].id;
    const others = [];
    for (const token of this.tokens) {
      if (token.id === id && token.index !== tokenIndex) others.push(token.index);
    }
    return others;
  }

  /** Logit lens at a layer for a token: the top next-token candidates [{ text, p }], best first. */
  lens(layer, tokenIndex) {
    const start = (layer * this.N + tokenIndex) * this.K;
    const guesses = [];
    for (let rank = 0; rank < this.K; rank++) {
      const vocabIndex = this.arrays.lensId[start + rank];
      guesses.push({ text: this.meta.vocab[vocabIndex], p: this.arrays.lensP[start + rank] });
    }
    return guesses;
  }

  /**
   * A number that identifies the top guess at a layer for a token. Two floors have the same
   * top guess exactly when these numbers are equal (comparing the text could be fooled by
   * two different tokens that are written the same).
   */
  topGuessId(layer, tokenIndex) {
    return this.arrays.lensId[(layer * this.N + tokenIndex) * this.K];
  }

  /** Floors (2 and up) on which the top guess for a token differs from the floor below. */
  guessChanges(tokenIndex) {
    const floors = [];
    for (let layer = 2; layer <= this.L; layer++) {
      if (this.topGuessId(layer, tokenIndex) !== this.topGuessId(layer - 1, tokenIndex)) floors.push(layer);
    }
    return floors;
  }

  /** Logit-lens probability, at this layer, of the token that really comes next (null for a last token). */
  nextProb(layer, tokenIndex) {
    if (this.tokens[tokenIndex].last) return null;
    return this.arrays.nextP[layer * this.N + tokenIndex];
  }

  /**
   * Attention of one sentence at transformer layer `layer` (1..L) as a T x T matrix,
   * row = the token doing the looking, column = the token looked at: { T, data }.
   * head = -1 averages over all heads. Returns null for layer 0 (embeddings have no attention).
   * The file holds one such matrix per layer per head, one after the other.
   */
  attention(sentence, layer, head = -1) {
    if (layer < 1 || layer > this.L) return null;
    const stored = this.arrays[`attn${sentence}`];
    const length = this.sentence(sentence).tokens.length;
    const matrixSize = length * length;
    const layerStart = (layer - 1) * this.H * matrixSize;
    const weights = new Float32Array(matrixSize);
    if (head >= 0) {
      for (let n = 0; n < matrixSize; n++) {
        weights[n] = stored[layerStart + head * matrixSize + n] / ATTENTION_SCALE;
      }
    } else {
      // the mean of all heads: add the heads up, then divide by how many there are
      for (let h = 0; h < this.H; h++) {
        for (let n = 0; n < matrixSize; n++) {
          weights[n] += stored[layerStart + h * matrixSize + n];
        }
      }
      for (let n = 0; n < matrixSize; n++) {
        weights[n] /= ATTENTION_SCALE * this.H;
      }
    }
    return { T: length, data: weights };
  }

  /**
   * Where a token looks at transformer layer `layer`: [{ i, w }] (token index, weight) over
   * the tokens of its own sentence up to and including itself (a token cannot look ahead).
   * head = -1 is the mean of all heads. Returns null for layer 0.
   */
  attentionRow(tokenIndex, layer, head = -1) {
    const token = this.tokens[tokenIndex];
    const matrix = this.attention(token.sentence, layer, head);
    if (!matrix) return null;
    const start = this.sentence(token.sentence).start;
    const row = [];
    for (let column = 0; column <= token.pos; column++) {
      row.push({ i: start + column, w: matrix.data[token.pos * matrix.T + column] });
    }
    return row;
  }

  /**
   * Attention head (0-based) that puts the most weight on token `from` when token
   * `tokenIndex` looks at layer `layer`. -1 if there is no such attention.
   */
  strongestHead(tokenIndex, from, layer) {
    const looking = this.tokens[tokenIndex];
    const lookedAt = this.tokens[from];
    if (layer < 1 || layer > this.L || lookedAt.sentence !== looking.sentence) return -1;
    const stored = this.arrays[`attn${looking.sentence}`];
    const length = this.sentence(looking.sentence).tokens.length;
    let bestHead = -1;
    let bestWeight = -1;
    for (let h = 0; h < this.H; h++) {
      const weight = stored[((layer - 1) * this.H + h) * length * length + looking.pos * length + lookedAt.pos];
      if (weight > bestWeight) {
        bestWeight = weight;
        bestHead = h;
      }
    }
    return bestHead;
  }
}

/** True when a token continues the word before it (no leading space, not the first token). */
export function continuesWord(text, pos) {
  const startsWithSpace = /^[\s]/.test(text);
  const startsWithLetterOrDigit = /^[\p{L}\p{N}]/u.test(text);
  return pos > 0 && !startsWithSpace && startsWithLetterOrDigit;
}

/** A token as plain reading text: the leading space is layout, not content. */
export function plainToken(text) {
  const trimmed = text.replace(/\n/g, '↵').trim();
  if (trimmed === '') return '␣';
  return trimmed;
}

/** Visible form of a token: leading spaces and newlines made explicit. */
export function showToken(text) {
  return text.replace(/\n/g, '↵').replace(/^ /, '·').replace(/ /g, '␣') || '∅';
}
