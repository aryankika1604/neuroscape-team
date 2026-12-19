// Small pieces of page chrome: toast, the two tabs, the More menu, the Reset button,
// model status chip, help sheet, presentation mode and keyboard shortcuts.

import { bus, state } from '../core/state.js';

const TOAST_MS = 3800;               // how long a message stays on screen unless the caller says otherwise
const FLY_HELP = 'Fly mode: W A S D to move, Q / E down and up, drag to look, Shift to boost. F or Esc to leave.';

let toastTimer = 0;

/** Short for document.getElementById. */
function byId(id) {
  return document.getElementById(id);
}

/** Show a short message at the bottom of the page for `ms` milliseconds. */
export function toast(message, ms = TOAST_MS) {
  const element = byId('toast');
  element.textContent = message;
  element.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { element.hidden = true; }, ms);
}

/** Connect every button, menu and key of the page frame to the app. Called once at start-up. */
export function initChrome(app) {
  initMoreMenu();
  initModeButtons(app);
  initResetButton(app);
  byId('map-layout').addEventListener('change', (event) => app.setLayout(event.target.value));
  bus.on('layout', (layout) => { byId('map-layout').value = layout; });
  initModelChip();
  initHelp();
  initPresentation();
  initKeyboard(app);
}

// ------------------------------------------------- tabs, More menu, Reset

/** Open or close the More menu. */
function openMore(isOpen) {
  byId('more').hidden = !isOpen;
  byId('btn-more').setAttribute('aria-expanded', String(isOpen));
}

/** The More menu opens from its button and closes after a choice or a click elsewhere. */
function initMoreMenu() {
  const more = byId('more');
  byId('btn-more').addEventListener('click', (event) => {
    event.stopPropagation();
    openMore(more.hidden);
  });
  window.addEventListener('pointerdown', (event) => {
    if (!more.hidden && !event.target.closest('#more-wrap')) openMore(false);
  });
  // The menu closes when one of its buttons is pressed or one of its lists is changed
  // (a click that only opens a list must leave it open).
  more.addEventListener('click', (event) => {
    if (event.target.closest('button')) openMore(false);
  });
  more.addEventListener('change', () => openMore(false));
}

/** The two tabs, and the two lab entries of the More menu. */
function initModeButtons(app) {
  const more = byId('more');

  for (const button of document.querySelectorAll('#tabs [data-mode]')) {
    button.addEventListener('click', () => {
      if (button.dataset.mode === 'llm') app.lab.setKind('tower');
      app.setMode(button.dataset.mode);
    });
  }
  more.querySelector('[data-kind=space]').addEventListener('click', () => {
    app.lab.setKind('space');
    app.setMode('llm');
  });
  byId('more-text').addEventListener('click', () => {
    app.lab.setKind('tower');
    app.setMode('llm');
    app.lab.tower.openText();
  });

  bus.on('mode', () => syncMode(app));
  bus.on('labkind', () => syncMode(app));
  // "Your text" needs the local server; say so instead of offering something that cannot work
  bus.on('labserver', (hasServer) => {
    const button = byId('more-text');
    button.disabled = !hasServer;
    if (hasServer) button.title = 'Run the model on a sentence you type';
    else button.title = 'Needs the local server. In a terminal: cd pipeline && uv run python llm_server.py';
  });
  byId('more-text').disabled = true;
  syncMode(app);
}

/** Make the tabs and the More menu show which tab and which view of the lab are open. */
function syncMode(app) {
  const inLab = state.mode === 'llm';
  const tabs = byId('tabs');

  document.body.classList.toggle('lab', inLab);
  if (!inLab) openMore(false);
  byId('help').hidden = true;
  tabs.querySelector('[data-mode=llm]').classList.toggle('active', inLab);
  tabs.querySelector('[data-mode=explore]').classList.toggle('active', !inLab);
  const spaceView = inLab && app.lab.kind === 'space';
  byId('more').querySelector('[data-kind=space]').classList.toggle('active', spaceView);
  byId('btn-more').classList.toggle('active', spaceView);
}

/** In the lab, "reset" belongs to the lab; on the Related words tab it clears the word and flies home. */
function resetView(app) {
  if (state.mode === 'llm') {
    app.lab.resetView();
    return;
  }
  app.clearSelection();
  app.rig.reset();
}

/** The Reset button. Fly mode has no button (it is on the F key), so it says how to steer when it starts. */
function initResetButton(app) {
  byId('btn-reset').addEventListener('click', () => resetView(app));
  app.rig.onModeChange = (cameraMode) => {
    if (cameraMode === 'fly') toast(FLY_HELP);
  };
}

// ------------------------------------------------------------ model status

/** The chip that says whether the CLIP text model in the browser is downloading, ready or unavailable. */
function initModelChip() {
  const chip = byId('model-chip');
  bus.on('model', (status) => {
    chip.classList.remove('ready', 'busy');
    if (status.state === 'loading') {
      chip.classList.add('busy');
      if (status.fraction) chip.textContent = `Downloading the AI model ${(status.fraction * 100).toFixed(0)}%`;
      else chip.textContent = 'Starting the AI model…';
    } else if (status.state === 'ready') {
      chip.classList.add('ready');
      chip.textContent = 'AI model: running in your browser';
    } else if (status.state === 'error') {
      chip.textContent = 'AI model: unavailable';
    }
  });
}

// -------------------------------------------------------------------- help

/** The help sheet opens from the ? button. */
function initHelp() {
  const help = byId('help');
  byId('btn-help').addEventListener('click', () => { help.hidden = false; });
  byId('btn-words-help').addEventListener('click', () => { help.hidden = false; });
  // a click on the dark area around the sheet, or on its close button, closes it
  help.addEventListener('click', (event) => {
    if (event.target === help || event.target.classList.contains('close')) help.hidden = true;
  });
}

// ------ presentation mode: one key or one button hides every control and goes full screen

/** True while presentation mode is on. */
function isPresenting() {
  return document.body.classList.contains('present');
}

/** Turn presentation mode on or off. */
function setPresent(isOn) {
  if (isOn === isPresenting()) return;
  document.body.classList.toggle('present', isOn);
  openMore(false);
  if (isOn) {
    document.documentElement.requestFullscreen?.().catch(() => { /* not allowed here: the controls are still hidden */ });
  } else if (document.fullscreenElement) {
    document.exitFullscreen?.().catch(() => { /* already left */ });
  }
  if (isOn) toast('Press P or Esc to bring the controls back', 2600);
  bus.emit('present', isOn);
}

/** The Present button, and leaving presentation mode when full screen ends. */
function initPresentation() {
  byId('btn-present').addEventListener('click', () => setPresent(true));
  // leaving full screen by any other route (the browser handles Esc itself) also brings the controls back
  document.addEventListener('fullscreenchange', () => {
    if (!document.fullscreenElement) setPresent(false);
  });
}

// ---------------------------------------------------------------- keyboard

/** Esc closes or stops one thing at a time: whatever is "on top" goes first. */
function handleEscape(app) {
  const help = byId('help');
  const inLab = state.mode === 'llm';
  if (!help.hidden) { help.hidden = true; return; }
  if (!byId('more').hidden) { openMore(false); return; }
  if (inLab && app.lab.stopStory()) return;          // Esc first hands control back from a story
  if (isPresenting()) { setPresent(false); return; }
  if (inLab && app.lab.escape()) return;             // the lab had something to close
  if (app.rig.mode === 'fly') { app.toggleFly(); return; }
  if (!inLab) app.clearSelection();
}

/** Keyboard shortcuts: F fly, R reset, B bloom, P present, / search, ? help, Esc. */
function initKeyboard(app) {
  window.addEventListener('keydown', (event) => {
    // keys typed into a field, and browser shortcuts, are left alone
    if (event.target.matches?.('input, textarea, select') || event.metaKey || event.ctrlKey || event.altKey) return;
    const inLab = state.mode === 'llm';
    switch (event.key) {
      case 'f': case 'F':
        if (!inLab) app.toggleFly();
        break;
      case 'r': case 'R':
        resetView(app);
        break;
      case 'b': case 'B':
        app.toggleBloom();
        toast(app.bloomOn ? 'Bloom on' : 'Bloom off', 1200);
        break;
      case 'p': case 'P':
        setPresent(!isPresenting());
        break;
      case '/':
        if (!inLab) {
          byId('q').focus();
          event.preventDefault();
        }
        break;
      case '?':
        byId('help').hidden = !byId('help').hidden;
        break;
      case 'Escape':
        handleEscape(app);
        break;
      default:
        return;
    }
  });
}
