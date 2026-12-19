// The Universe owns every per-item array (embeddings, layouts, colours, state) and
// the morph mechanism shared by all renderables:
//
//     position on screen = mix(a, b, mix)
//
// `a` and `b` are uploaded to the GPU as two vertex attributes; `cur` is the same
// blend kept on the CPU for picking and labels.

import * as THREE from 'three';
import { Space, place } from '../data/embeddings.js';
import { easeInOut } from '../core/state.js';

export const KIND = { TEXT: 0, IMAGE: 1, USER_TEXT: 2 };     // a stored word, a stored photo, a phrase typed by the viewer
export const STATE = { NORMAL: 0, NEIGHBOUR: 1, SELECTED: 2 };

const EXTRA_ITEMS = 192;             // room for this many phrases typed by the viewer
const NOT_BORN = -100;               // "birth time" of items that were there from the start
const MIN_IMAGE_SIMILARITY = 0.2;    // photos less similar than this are not shown as a match
const NEW_ITEM_ANCHOR = 0.25;        // how far a new item may move away from its best match (see place())
const NEW_ITEM_JITTER = 3.5;         // a new item is shifted by up to half of this, so it never sits exactly on another
const CATEGORY_VOTERS = 5;           // a new item takes the category of its 5 most similar concepts

/** True for photographs. */
export function isImageKind(kind) {
  return kind === KIND.IMAGE;
}

export class Universe {
  /** `data` is what loadUniverse() returns: the settings (meta) and the arrays of numbers. */
  constructor(data) {
    const meta = data.meta;
    this.meta = meta;
    this.nText = meta.nText;
    this.baseCount = meta.count;
    this.count = meta.count;
    this.capacity = meta.count + EXTRA_ITEMS;

    this.categories = [];
    for (const category of meta.categories) {
      this.categories.push({ ...category, rgb: new THREE.Color(category.color) });
    }
    this.labels = meta.labels.slice();
    this.cats = new Uint8Array(this.capacity);          // category index of every item
    this.cats.set(meta.cats);
    this.credits = data.credits;
    this.space = new Space(meta.dim, this.capacity, data.emb);
    // The average vector of all texts and of all images (a new vector has its average subtracted).
    this.means = { text: data.means.subarray(0, meta.dim), image: data.means.subarray(meta.dim, 2 * meta.dim) };

    // Both map layouts, with room for typed phrases.
    this.layouts = { umap: padded(data.umap, this.capacity, 3), pca: padded(data.pca, this.capacity, 3) };
    this._createItemArrays();
    this._fillItemArrays();

    // ---- morph state ----
    this.mix = 1;
    this.moved = true;       // true on frames where `cur` changed
    this.stamp = 0;          // increments whenever `cur` changes
    this._anim = null;
    this.a.set(this.layouts.umap);
    this.b.set(this.layouts.umap);
    this.cur.set(this.layouts.umap);
    this._centroids = null;
    this._centroidStamp = -1;
  }

  /** Make the per-item arrays that are shared with the GPU. */
  _createItemArrays() {
    const capacity = this.capacity;
    // name -> [the array, how many numbers each item has in it]
    this._arrays = {
      a: [new Float32Array(capacity * 3), 3],             // position the morph starts from
      b: [new Float32Array(capacity * 3), 3],             // position the morph goes to
      color: [new Float32Array(capacity * 3), 3],
      kind: [new Float32Array(capacity), 1],              // one of KIND
      state: [new Float32Array(capacity), 1],             // one of STATE
      seed: [new Float32Array(capacity), 1],              // a random number per item, for twinkle and drift
      birth: [new Float32Array(capacity).fill(NOT_BORN), 1],   // time the item was added
      id: [new Float32Array(capacity), 1],                // the item's own index
      tile: [new Float32Array(capacity * 4), 4],          // where an image's picture is in the atlas
    };
    // name -> the GPU attributes made from that array (see attribute())
    this._attrs = {};
    for (const name of Object.keys(this._arrays)) this._attrs[name] = [];

    this.a = this._arrays.a[0];
    this.b = this._arrays.b[0];
    this.color = this._arrays.color[0];
    this.kind = this._arrays.kind[0];
    this.stateArr = this._arrays.state[0];
    this.seed = this._arrays.seed[0];
    this.birth = this._arrays.birth[0];
    this.id = this._arrays.id[0];
    this.tile = this._arrays.tile[0];
    this.cur = new Float32Array(capacity * 3);            // where every item is right now (CPU only)
  }

  /** Fill in colour, kind, seed and atlas tile for the items that come from the data files. */
  _fillItemArrays() {
    const atlas = this.meta.atlas;
    for (let i = 0; i < this.count; i++) {
      const rgb = this.categories[this.cats[i]].rgb;
      this.color.set([rgb.r, rgb.g, rgb.b], i * 3);
      this.kind[i] = i < this.nText ? KIND.TEXT : KIND.IMAGE;
      // a repeatable "random" number between 0 and 1 for each item
      this.seed[i] = fract(Math.sin(i * 12.9898) * 43758.5453);
      this.id[i] = i;
      if (i >= this.nText && atlas) {
        // images come after the texts; picture number j is in column `column`, row `row` of the atlas grid
        const j = i - this.nText;
        const column = j % atlas.cols;
        const row = Math.floor(j / atlas.cols);
        // [left, bottom, width, height] in texture coordinates (0..1, with 0 at the bottom)
        this.tile.set([column / atlas.cols, 1 - (row + 1) / atlas.rows, 1 / atlas.cols, 1 / atlas.rows], i * 4);
      }
    }
  }

  /** Create a GPU attribute over one of the shared arrays. */
  attribute(name, instanced = false) {
    const [array, itemSize] = this._arrays[name];
    let attribute;
    if (instanced) attribute = new THREE.InstancedBufferAttribute(array, itemSize);
    else attribute = new THREE.BufferAttribute(array, itemSize);
    attribute.setUsage(THREE.DynamicDrawUsage);
    this._attrs[name].push(attribute);
    return attribute;
  }

  /** Mark the named arrays as changed, so they are sent to the GPU again. */
  touch(...names) {
    for (const name of names) {
      for (const attribute of this._attrs[name]) attribute.needsUpdate = true;
    }
  }

  // ------------------------------------------------------------- morphing

  /** Animate every item from where it is now to `target` (a Float32Array of xyz). */
  morphTo(target, duration = 1.8, ease = easeInOut) {
    this.a.set(this.cur);
    this.b.set(target);
    this.mix = 0;
    this._anim = { t: 0, duration, ease };
    this.touch('a', 'b');
  }

  /** Called every frame: move a running morph forward by `dt` seconds. */
  update(dt) {
    if (!this._anim) return;
    const anim = this._anim;
    anim.t = Math.min(1, anim.t + dt / anim.duration);
    this.mix = anim.ease(anim.t);
    if (anim.t >= 1) this._anim = null;
    this._recompute();
  }

  /** cur = a + (b - a) * mix: the same linear blend the shaders do, kept on the CPU. */
  _recompute() {
    const { a, b, cur, mix } = this;
    const numbers = this.count * 3;
    for (let n = 0; n < numbers; n++) cur[n] = a[n] + (b[n] - a[n]) * mix;
    this.moved = true;
    this.stamp++;
  }

  /** Where item i is right now. */
  position(i, out = new THREE.Vector3()) {
    return out.fromArray(this.cur, i * 3);
  }

  /**
   * Mean position and spread of each category (text items of the original set).
   * Returns { pos: flat xyz per category, spread: average distance from that middle per category }.
   * The result is kept until the items move again.
   */
  centroids() {
    if (this._centroidStamp === this.stamp) return this._centroids;
    const categoryCount = this.categories.length;
    const cur = this.cur;
    const middle = new Float32Array(categoryCount * 3);
    const members = new Float32Array(categoryCount);
    const spread = new Float32Array(categoryCount);
    // middle of a category = the sum of its items' positions divided by how many there are
    for (let i = 0; i < this.nText; i++) {
      const c = this.cats[i];
      middle[c * 3] += cur[i * 3];
      middle[c * 3 + 1] += cur[i * 3 + 1];
      middle[c * 3 + 2] += cur[i * 3 + 2];
      members[c]++;
    }
    for (let c = 0; c < categoryCount; c++) {
      middle[c * 3] /= members[c];
      middle[c * 3 + 1] /= members[c];
      middle[c * 3 + 2] /= members[c];
    }
    // spread = the average distance of its items from that middle
    for (let i = 0; i < this.nText; i++) {
      const c = this.cats[i];
      spread[c] += Math.hypot(cur[i * 3] - middle[c * 3], cur[i * 3 + 1] - middle[c * 3 + 1], cur[i * 3 + 2] - middle[c * 3 + 2]);
    }
    for (let c = 0; c < categoryCount; c++) spread[c] /= members[c];
    this._centroids = { pos: middle, spread };
    this._centroidStamp = this.stamp;
    return this._centroids;
  }

  // ---------------------------------------------------------- similarity

  /**
   * The k most similar items of one kind (photos or words), most similar first, as { i, s }.
   * Similarity is always measured on the full vectors, never from distance on the map.
   * Items for which skip(index) is true are left out.
   */
  _rank(vec, k, wantImage, skip) {
    const kind = this.kind;
    // true for the items that must not be in the list
    function leaveOut(j) {
      if (skip(j)) return true;
      return isImageKind(kind[j]) !== wantImage;
    }
    return this.space.topK(vec, k, leaveOut);
  }

  /**
   * The `count` stored words most similar to `vec`, most similar first, as { i, s }
   * (item index and cosine similarity). Only the words from the data files are looked at:
   * photos and phrases typed by the viewer are left out. `leaveOut` is one item that must
   * not be in the list (the word itself), or -1.
   */
  nearestWords(vec, count, leaveOut = -1) {
    const storedCount = this.baseCount;
    function skip(j) {
      return j === leaveOut || j >= storedCount;
    }
    return this._rank(vec, count, false, skip);
  }

  /**
   * Up to `count` stored photos most similar to `vec`, best match first, as { i, s }.
   * Only photos at or above the cut-off (MIN_IMAGE_SIMILARITY) are returned, so the list
   * can be shorter than `count`, or empty: there is not a photo of everything.
   */
  nearestPhotos(vec, count) {
    const storedCount = this.baseCount;
    function skip(j) {
      return j >= storedCount;
    }
    const best = this._rank(vec, count, true, skip);
    const matches = [];
    for (const photo of best) {
      if (photo.s >= MIN_IMAGE_SIMILARITY) matches.push(photo);
    }
    return matches;
  }

  // ------------------------------------------------------------ states

  /** Give the listed items a state (one of STATE) and every other item the normal state. `pairs` is [[index, state]]. */
  setStates(pairs) {
    this.stateArr.fill(0, 0, this.count);
    for (const [index, itemState] of pairs) this.stateArr[index] = itemState;
    this.touch('state');
  }

  // ------------------------------------------------------------- growth

  /**
   * Add a phrase typed by the viewer. `vec` is its vector, already centred and of length 1;
   * `now` is the time of the frame loop, so the new star can pop in. Returns its item number.
   */
  addPhrase(label, vec, now, layout = 'umap') {
    const i = this.space.add(vec);
    // The map was built from the stored words, so the phrase is placed among the stored words
    // most similar to it (see place() in data/embeddings.js), a little off so it never sits on one.
    const storedWords = this.nText;
    function notAStoredWord(j) {
      return j >= storedWords;
    }
    const { pos, neighbours } = place(this.space, vec, this.layouts.umap, { skip: notAStoredWord, anchor: NEW_ITEM_ANCHOR });
    const position = [pos[0] + jitter(), pos[1] + jitter(), pos[2] + jitter()];
    this.layouts.umap.set(position, i * 3);
    const pca = place(this.space, vec, this.layouts.pca, { skip: notAStoredWord, anchor: NEW_ITEM_ANCHOR }).pos;
    const pcaPosition = [pca[0] + jitter(), pca[1] + jitter(), pca[2] + jitter()];
    this.layouts.pca.set(pcaPosition, i * 3);
    const visiblePosition = layout === 'pca' ? pcaPosition : position;
    const category = this._voteCategory(neighbours);

    this.count = this.space.count;
    this.labels[i] = label;
    this.cats[i] = category;
    this.kind[i] = KIND.USER_TEXT;
    this.id[i] = i;
    this.seed[i] = Math.random();
    this.birth[i] = now;
    const rgb = this.categories[category].rgb;
    this.color.set([rgb.r, rgb.g, rgb.b], i * 3);

    // the new star appears at its place at once, without an animation
    this.a.set(visiblePosition, i * 3);
    this.b.set(visiblePosition, i * 3);
    this.cur.set(visiblePosition, i * 3);
    this.touch('a', 'b', 'color', 'kind', 'seed', 'birth', 'id');
    this.stamp++;
    this.moved = true;
    return i;
  }

  /** Inherit the category of the most similar existing concepts (weighted majority of the top 5). */
  _voteCategory(nearest) {
    const votes = new Map();                     // category -> sum of the similarities of its voters
    for (const voter of nearest.slice(0, CATEGORY_VOTERS)) {
      const category = this.cats[voter.i];
      votes.set(category, (votes.get(category) ?? 0) + voter.s);
    }
    let winner;
    let mostVotes = -Infinity;
    for (const [category, total] of votes) {
      if (total > mostVotes) {
        winner = category;
        mostVotes = total;
      }
    }
    return winner;
  }

  /** Index of the text item with this label (upper and lower case count as the same), or -1. */
  find(label) {
    const wanted = label.trim().toLowerCase();
    for (let i = 0; i < this.count; i++) {
      if (this.labels[i].toLowerCase() === wanted && !isImageKind(this.kind[i])) return i;
    }
    return -1;
  }
}

/** A copy of `source` in a new array with room for `capacity` items of `itemSize` numbers each. */
function padded(source, capacity, itemSize) {
  const array = new Float32Array(capacity * itemSize);
  array.set(source);
  return array;
}

/** A small random shift, so that a new item never sits exactly on top of another. */
function jitter() {
  return (Math.random() - 0.5) * NEW_ITEM_JITTER;
}

/** The part of a number after the decimal point. */
function fract(x) {
  return x - Math.floor(x);
}
