// A small event bus, the shared app state, and two helpers used everywhere.

// event name -> list of functions to call when that event is emitted
const listeners = new Map();

export const bus = {
  /** Call `callback` every time `eventName` is emitted. */
  on(eventName, callback) {
    if (!listeners.has(eventName)) listeners.set(eventName, []);
    listeners.get(eventName).push(callback);
  },
  /** Tell everyone who listens for `eventName`, in the order they signed up. */
  emit(eventName, payload) {
    const callbacks = listeners.get(eventName) ?? [];
    for (const callback of callbacks) callback(payload);
  },
};

export const state = {
  mode: 'explore',     // the tab that is open: llm (the LLM Lab) | explore (Related words)
  selected: -1,        // item number of the chosen word, or -1
  hovered: -1,
  neighbours: [],      // [{ i, s }] the 8 stored words most similar to the chosen word (i = item, s = similarity)
  photos: [],          // [{ i, s }] stored photos that match the chosen word (at most three, often fewer)
  time: 0,
};

/** Easing for animations, t from 0 to 1: slow start, fast middle, slow end. */
export function easeInOut(t) {
  if (t < 0.5) return 4 * t * t * t;
  return 1 - Math.pow(-2 * t + 2, 3) / 2;
}

// The five characters that have a special meaning in HTML, and what to write instead.
const HTML_ESCAPES = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };

/** Make any text safe to put inside HTML (labels typed by the user go through this). */
export function escapeHtml(text) {
  return String(text).replace(/[&<>"']/g, (character) => HTML_ESCAPES[character]);
}
