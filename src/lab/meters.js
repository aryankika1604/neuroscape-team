// "How alike" meters of the tower.
//
// When two sentences stand as two rows on a floor, a small meter sits between every pair
// of matching words (the same token in both rows). It shows one number: how alike the
// model's two internal states of that word are on this floor. The number is the cosine
// similarity that the pipeline stored in the trace, written as a percentage:
// 100% = the two states point the same way, 0% = they have nothing in common.
//
// A meter is ordinary HTML laid over the 3D picture, like the answer card (card.js).

import { screenPoint } from './card.js';

const MANY_METERS = 3;                 // with more meters than this, each one is written short ("53%")

export class AlikeMeters {
  constructor(container, camera, canvas) {
    this.container = container;
    this.camera = camera;
    this.canvas = canvas;
    this.elements = [];
  }

  /** Make sure there are exactly `count` meters. */
  setCount(count) {
    while (this.elements.length < count) {
      const element = document.createElement('div');
      element.className = 'alike-meter';
      element.innerHTML = '<span></span><div class="alike-bar"><i></i></div>';
      this.container.appendChild(element);
      this.elements.push(element);
    }
    while (this.elements.length > count) {
      this.elements.pop().remove();
    }
    for (const element of this.elements) {
      element.classList.toggle('small', count > MANY_METERS);
    }
  }

  /** Remove every meter. */
  clear() {
    this.setCount(0);
  }

  /** Give meter number `index` its value: a cosine similarity, at most 1. */
  setValue(index, cosine) {
    const element = this.elements[index];
    if (!element) return;
    const text = alikeText(cosine);
    element.title = text;
    // when there are many meters there is only room for the number
    const isSmall = element.classList.contains('small');
    element.firstElementChild.textContent = isSmall ? text.replace(' alike', '') : text;
    // the bar is full at 100% and empty at 0% (or below)
    const width = Math.max(0, Math.min(100, cosine * 100));
    element.querySelector('i').style.width = `${width.toFixed(1)}%`;
  }

  /** Centre meter number `index` on a 3D point. */
  place(index, worldPoint) {
    const element = this.elements[index];
    if (!element) return;
    const point = screenPoint(worldPoint, this.camera, this.canvas);
    if (!point) {
      element.style.display = 'none';
      return;
    }
    element.style.display = '';
    element.style.transform = `translate(${point.x.toFixed(1)}px, ${point.y.toFixed(1)}px) translate(-50%, -50%)`;
  }
}

/** A cosine similarity as the words on a meter, for example 0.53 -> "53% alike". */
export function alikeText(cosine) {
  return `${Math.round(cosine * 100)}% alike`;
}
