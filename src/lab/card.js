// The answer card of the tower.
//
// At the end of the sentence, on the floor in focus, one card says what the model would
// write next if it were read out on that floor: its top guess with its probability, and
// up to two runner-ups as smaller bars. All bars use the same scale, 0 to 100 %.
// Only the top floor is the model's real answer; the card says so on every other floor.
//
// A card is ordinary HTML laid over the 3D picture. Every frame its 3D anchor point is
// projected with the camera and the card is moved to that place on screen.

import * as THREE from 'three';
import { escapeHtml } from '../core/state.js';

const MAX_RUNNERS = 2;                 // runner-up guesses shown under the top guess
const LONG_WORD = 9;                   // a top guess with more letters than this is written smaller
const SCREEN_MARGIN = 8;               // pixels kept between a card and the edge of its area

const projected = new THREE.Vector3();

export class AnswerCards {
  constructor(container, camera, canvas) {
    this.container = container;
    this.camera = camera;
    this.canvas = canvas;
    this.elements = [];
  }

  /** Make sure there are exactly `count` cards (one per sentence that is shown). */
  setCount(count) {
    while (this.elements.length < count) {
      const element = document.createElement('div');
      element.className = 'answer-card';
      this.container.appendChild(element);
      this.elements.push(element);
    }
    while (this.elements.length > count) {
      this.elements.pop().remove();
    }
  }

  /** Remove every card. */
  clear() {
    this.setCount(0);
  }

  /**
   * Fill card number `index`. `content` is
   *   { heading, final, compact, guesses: [{ word, share }], note, before }
   * guesses[0] is the top guess; `share` is a probability from 0 to 1. An empty list
   * means there is no guess to show. `before` is an optional extra line. A compact card
   * (used when two rows each have one) shows the top guess only.
   */
  setContent(index, content) {
    const element = this.elements[index];
    if (!element) return;
    element.classList.toggle('final', content.final);
    element.classList.toggle('compact', content.compact);
    element.innerHTML = cardHtml(content);
  }

  /**
   * Put card number `index` at a 3D point: its left edge, at middle height, sits there.
   * `area` = { top, bottom } in screen pixels is the part of the screen the controls leave
   * free; a card is pushed back inside it rather than drawn under the controls.
   * Returns the screen height of the card's top edge (or null if the card is not shown),
   * so that the next card can be kept above this one.
   */
  place(index, worldPoint, area) {
    const element = this.elements[index];
    if (!element) return;
    const point = screenPoint(worldPoint, this.camera, this.canvas);
    if (!point) {
      element.style.display = 'none';
      return null;
    }
    const rect = this.canvas.getBoundingClientRect();
    let x = point.x;
    let y = point.y;
    element.style.display = '';
    const halfHeight = element.offsetHeight / 2;
    const lowestY = area.bottom - SCREEN_MARGIN - halfHeight;
    const highestY = area.top + SCREEN_MARGIN + halfHeight;
    if (y > lowestY) y = lowestY;
    if (y < highestY) y = highestY;
    const furthestRight = rect.right - SCREEN_MARGIN - element.offsetWidth;
    if (x > furthestRight) x = furthestRight;
    element.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px) translate(0, -50%)`;
    return y - halfHeight;
  }
}

/**
 * Where a 3D point is on the screen, in CSS pixels: { x, y }. Returns null when the point
 * is behind the camera. The camera's projection gives -1..1 across the picture; that is
 * turned into pixels of the canvas.
 */
export function screenPoint(worldPoint, camera, canvas) {
  projected.copy(worldPoint).project(camera);
  const behindCamera = projected.z > 1;
  if (behindCamera) return null;
  const rect = canvas.getBoundingClientRect();
  return {
    x: rect.left + (projected.x * 0.5 + 0.5) * rect.width,
    y: rect.top + (-projected.y * 0.5 + 0.5) * rect.height,
  };
}

/** A probability as a whole percentage, for example 0.47 -> "47%". */
export function percent(share) {
  return `${Math.round(share * 100)}%`;
}

/**
 * A guessed token as words a person can read. Tokens that would look empty or broken
 * on screen are spelled out: a run of underscores is "____ (a blank)", a bare space is
 * "(a space)".
 */
export function guessWord(text) {
  if (text.includes('\n')) return '(a new line)';
  const word = text.trim();
  if (word === '') return '(a space)';
  if (/^_+$/.test(word)) return `${word} (a blank)`;
  if (word === '<|endoftext|>') return '(end of the text)';
  return word;
}

/** The HTML of one card. */
function cardHtml(content) {
  let html = `<div class="answer-head">${escapeHtml(content.heading)}</div>`;
  if (content.guesses.length === 0) {
    html += '<div class="answer-none">No guess yet</div>';
  } else {
    const top = content.guesses[0];
    let topClass = 'answer-top';
    if (top.word.length > LONG_WORD) topClass += ' long';
    html += `<div class="${topClass}"><span class="answer-word">${escapeHtml(top.word)}</span><span class="answer-share">${percent(top.share)}</span></div>`;
    html += barHtml(top.share);
    let runners = content.guesses.slice(1, 1 + MAX_RUNNERS);
    if (content.compact) runners = [];
    for (const runner of runners) {
      html += `<div class="answer-runner"><span class="answer-word">${escapeHtml(runner.word)}</span><span class="answer-share">${percent(runner.share)}</span></div>`;
      html += barHtml(runner.share);
    }
  }
  if (content.before) html += `<div class="answer-before">${escapeHtml(content.before)}</div>`;
  if (content.note && !content.compact) html += `<div class="answer-note">${escapeHtml(content.note)}</div>`;
  return html;
}

/** A bar whose length is a probability: the full width of the card is 100 %. */
function barHtml(share) {
  const width = Math.max(0, Math.min(100, share * 100));
  return `<div class="answer-bar"><i style="width:${width.toFixed(1)}%"></i></div>`;
}
