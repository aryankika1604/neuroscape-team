// Search box: the stored words that match what is typed, and a last row that takes the
// text exactly as typed. For that row the CLIP model runs in the browser.

import { escapeHtml } from '../core/state.js';
import { isImageKind } from '../scene/universe.js';
import { toast } from './chrome.js';

const MATCHES_WANTED = 8;            // stop looking after this many labels of each kind have matched
const MATCHES_SHOWN = 7;
const HIDE_DELAY_MS = 120;           // the list stays a moment after the field loses focus, so a click on it still counts

// The suggestions on screen, in order: [{ type: 'item', i } | { type: 'ai', query }].
// The last one is always "use it as typed". `activeRow` is the highlighted one (-1 = none).
let rows = [];
let activeRow = -1;

/** Connect the search field and its list of suggestions to the app. */
export function initSearch(app) {
  const input = document.getElementById('q');
  const box = document.getElementById('suggest');

  input.addEventListener('input', () => renderSuggestions(app, input, box));
  input.addEventListener('focus', () => renderSuggestions(app, input, box));
  input.addEventListener('blur', () => setTimeout(() => { box.hidden = true; }, HIDE_DELAY_MS));
  input.addEventListener('keydown', (event) => {
    if (event.key === 'ArrowDown') {
      activeRow = Math.min(rows.length - 1, activeRow + 1);
      highlightActiveRow(box);
      event.preventDefault();
    } else if (event.key === 'ArrowUp') {
      activeRow = Math.max(-1, activeRow - 1);
      highlightActiveRow(box);
      event.preventDefault();
    } else if (event.key === 'Enter') {
      // Enter takes the highlighted suggestion; without one it takes the text as typed
      if (activeRow >= 0) chooseRow(app, input, box, activeRow);
      else chooseRow(app, input, box, rows.length - 1);
      event.preventDefault();
    } else if (event.key === 'Escape') {
      input.blur();
    }
    event.stopPropagation();                   // typing here must not trigger the global shortcuts
  });
}

/** Text items whose label starts with the query (shortest first), then ones that contain it. */
function matchingItems(app, query) {
  const u = app.u;
  const wanted = query.toLowerCase();
  const startsWith = [];
  const contains = [];
  for (let i = 0; i < u.count && startsWith.length < MATCHES_WANTED; i++) {
    if (isImageKind(u.kind[i])) continue;
    const label = u.labels[i].toLowerCase();
    if (label.startsWith(wanted)) startsWith.push(i);
    else if (contains.length < MATCHES_WANTED && label.includes(wanted)) contains.push(i);
  }
  startsWith.sort((first, second) => u.labels[first].length - u.labels[second].length);
  return [...startsWith, ...contains].slice(0, MATCHES_SHOWN);
}

/** Draw the list of suggestions for what is in the field now. */
function renderSuggestions(app, input, box) {
  const u = app.u;
  const query = input.value.trim();
  if (!query) {
    box.hidden = true;
    rows = [];
    return;
  }
  rows = [];
  for (const index of matchingItems(app, query)) rows.push({ type: 'item', i: index });
  rows.push({ type: 'ai', query });
  // an exact match is highlighted straight away, so Enter goes to it
  const firstIsExact = rows.length > 1 && u.labels[rows[0].i].toLowerCase() === query.toLowerCase();
  activeRow = firstIsExact ? 0 : -1;

  let html = '';
  for (let n = 0; n < rows.length; n++) {
    const row = rows[n];
    if (row.type === 'ai') {
      html += `<div class="row ai" data-n="${n}">✦ Use “${escapeHtml(row.query)}” as typed: the AI model runs in your browser<small>Enter</small></div>`;
      continue;
    }
    const category = u.categories[u.cats[row.i]];
    const classes = n === activeRow ? 'row on' : 'row';
    html += `<div class="${classes}" data-n="${n}"><span class="dot" style="color:${category.color}"></span>${escapeHtml(u.labels[row.i])}<small>${escapeHtml(category.name)}</small></div>`;
  }
  box.innerHTML = html;
  box.hidden = false;
  for (const element of box.querySelectorAll('.row')) {
    // mousedown, not click: the field must not lose focus (and hide the list) before the choice is made
    element.addEventListener('mousedown', (event) => {
      event.preventDefault();
      chooseRow(app, input, box, Number(element.dataset.n));
    });
  }
}

/** Mark the active suggestion (arrow keys move it). */
function highlightActiveRow(box) {
  const elements = box.querySelectorAll('.row');
  for (let n = 0; n < elements.length; n++) {
    elements[n].classList.toggle('on', n === activeRow);
  }
}

/** Act on suggestion number n: choose that stored word, or the text exactly as typed. */
async function chooseRow(app, input, box, n) {
  const row = rows[n] ?? rows[rows.length - 1];
  if (!row) return;
  box.hidden = true;
  input.blur();
  if (row.type === 'item') {
    app.select(row.i);
    return;
  }
  try {
    await app.choosePhrase(row.query);
  } catch (err) {
    toast(`The AI model could not run: ${err.message}`);
  }
}
