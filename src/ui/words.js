// The "Related words" tab: the line that says what to do, five words to try, the first look
// (if the viewer does nothing for two seconds, the first word is chosen for them), and the
// trail of the last words the viewer walked through.

import { bus, state, escapeHtml } from '../core/state.js';

// Five everyday things to start from. Each one has at least three photos above the photo cut-off
// and eight neighbours that are easy to read (both measured from the stored vectors).
export const START_WORDS = ['dog', 'ocean', 'coffee', 'piano', 'bicycle'];
const FIRST_LOOK_MS = 2000;                               // how long the page waits before it picks the first word itself
const INPUT_EVENTS = ['pointerdown', 'keydown', 'wheel']; // any of these means the viewer has taken over
const TRAIL_LENGTH = 5;                                   // the trail remembers this many words

let firstLookTimer = null;                                // the waiting timer, or null when nothing is waiting
let trail = [];                                           // item numbers of the last words chosen, oldest first

/** Connect the line and the five words to the app. */
export function initWords(app) {
  const section = document.getElementById('words');
  const chips = document.getElementById('words-chips');
  const trailBox = document.getElementById('words-trail');
  drawChips(app, chips);
  showSection(section);

  bus.on('mode', (mode) => {
    showSection(section);
    // the first look starts every time the tab is opened
    if (mode === 'explore') startFirstLook(app);
    else cancelFirstLook();
  });
  bus.on('select', (index) => {
    cancelFirstLook();
    markChosenChip(app, chips);
    if (index >= 0) addToTrail(index);
    drawTrail(app, trailBox);
  });
  // capture: a field that stops its own key events from spreading must still count as input
  for (const name of INPUT_EVENTS) {
    window.addEventListener(name, cancelFirstLook, { capture: true, passive: true });
  }
}

/** The line and the words are shown on the Related words tab only. */
function showSection(section) {
  section.hidden = state.mode !== 'explore';
}

/** One button per start word. A click chooses that word. */
function drawChips(app, chips) {
  let html = '';
  for (const word of START_WORDS) {
    if (app.u.find(word) < 0) continue;          // not in the vocabulary: no button for it
    html += `<button data-word="${escapeHtml(word)}" aria-pressed="false">${escapeHtml(word)}</button>`;
  }
  chips.innerHTML = html;
  for (const button of chips.querySelectorAll('button')) {
    button.addEventListener('click', () => chooseWord(app, button.dataset.word));
  }
}

/** Light the button of the word that is chosen now, if it is one of the five. */
function markChosenChip(app, chips) {
  let chosenWord = '';
  if (state.selected >= 0) chosenWord = app.u.labels[state.selected];
  for (const button of chips.querySelectorAll('button')) {
    const isChosen = button.dataset.word === chosenWord;
    button.classList.toggle('active', isChosen);
    button.setAttribute('aria-pressed', String(isChosen));
  }
}

/**
 * Remember that word `index` was chosen. A word that is already in the trail means the
 * viewer went back to it: the trail is cut there. Otherwise the word is added at the end.
 */
function addToTrail(index) {
  const place = trail.indexOf(index);
  if (place >= 0) {
    trail = trail.slice(0, place + 1);
    return;
  }
  trail.push(index);
  if (trail.length > TRAIL_LENGTH) trail.shift();          // the oldest word is forgotten
}

/** Draw the trail: one button per word, the current word last. It is shown from the second word on. */
function drawTrail(app, trailBox) {
  trailBox.hidden = trail.length < 2;
  let html = '';
  for (let n = 0; n < trail.length; n++) {
    const index = trail[n];
    const isCurrent = index === state.selected;
    if (n > 0) html += '<span aria-hidden="true">›</span>';
    html += `<button data-index="${index}" class="${isCurrent ? 'active' : ''}" title="Go back to this word">${escapeHtml(app.u.labels[index])}</button>`;
  }
  trailBox.innerHTML = html;
  for (const button of trailBox.querySelectorAll('button')) {
    button.addEventListener('click', () => app.select(Number(button.dataset.index)));
  }
}

/** Make `word` the chosen word. */
function chooseWord(app, word) {
  const index = app.u.find(word);
  if (index >= 0) app.select(index);
}

/** Start waiting: if the viewer does nothing for two seconds, the first word is chosen. */
export function startFirstLook(app) {
  cancelFirstLook();
  if (state.selected >= 0) return;               // a word is chosen already
  firstLookTimer = setTimeout(() => endFirstLook(app), FIRST_LOOK_MS);
}

/** Stop waiting. Called on any input, and when a word is chosen or the tab is left. */
function cancelFirstLook() {
  if (firstLookTimer === null) return;
  clearTimeout(firstLookTimer);
  firstLookTimer = null;
}

/** The two seconds are over: choose the first word, unless a word is chosen by now. */
function endFirstLook(app) {
  firstLookTimer = null;
  const nothingChosen = state.mode === 'explore' && state.selected < 0;
  if (nothingChosen) chooseWord(app, START_WORDS[0]);
}
