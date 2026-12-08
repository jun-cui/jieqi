// The GUI's own window (an app window: no tabs, no address bar). The first time it is fitted to
// the screen: nine tenths of its height and a third wider than tall, which is the board at full
// height with a roomy engine panel beside it. After that it opens as the user left it: its size
// and place are kept in the settings, and the server asks the browser for them when it opens the
// window. A browser that is already running ignores that request, so the page also puts its window
// right itself. Only a window the server opened (?app) is touched: a browser tab, or a phone on the
// local network, is left as it is.

/** Width over height of a window fitted to the screen. */
const ASPECT = 1.35;
/** How often to look whether the window was resized or moved: browsers have no event for a move. */
const LOOK_MS = 2000;

const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), Math.max(lo, hi));

/** Whether the server opened this page as an app; the mark outlives reloads of the window. */
function isAppWindow() {
  if (new URLSearchParams(location.search).has('app')) sessionStorage.setItem('jieqi-app-window', '1');
  return sessionStorage.getItem('jieqi-app-window') === '1';
}

/** The window's size and place now; null while it is minimized. */
function current() {
  if (document.visibilityState === 'hidden') return null;
  return { width: outerWidth, height: outerHeight, left: screenX, top: screenY };
}

/**
 * Puts the window where `saved` ({ width, height, left, top }) says, or fits it to the screen if
 * nothing is saved, keeping it on the screen either way; then calls `save` with its size and place
 * whenever the user changes them.
 */
export function placeWindow(saved, save) {
  if (!isAppWindow()) return;
  const area = { left: screen.availLeft ?? 0, top: screen.availTop ?? 0, width: screen.availWidth, height: screen.availHeight };
  let want = saved?.width > 0 && saved?.height > 0 ? saved : null;
  if (!want) {
    const height = Math.round(area.height * 0.9);
    const width = Math.round(height * ASPECT);
    want = { width, height, left: area.left + (area.width - width) / 2, top: area.top + (area.height - height) / 2 };
  }
  const width = Math.min(Math.round(want.width), area.width);
  const height = Math.min(Math.round(want.height), area.height);
  const left = Math.round(clamp(want.left ?? screenX, area.left, area.left + area.width - width));
  const top = Math.round(clamp(want.top ?? screenY, area.top, area.top + area.height - height));
  if (Math.abs(outerWidth - width) > 2 || Math.abs(outerHeight - height) > 2) resizeTo(width, height);
  if (Math.abs(screenX - left) > 2 || Math.abs(screenY - top) > 2) moveTo(left, top);

  let last = JSON.stringify(saved ?? null);
  setInterval(() => {
    const now = current();
    if (!now || JSON.stringify(now) === last) return;
    last = JSON.stringify(now);
    save(now);
  }, LOOK_MS);
  // As the window closes: where it was last, sent even as the page goes away.
  addEventListener('pagehide', () => {
    const now = current();
    if (now) navigator.sendBeacon('/api/settings', new Blob([JSON.stringify({ window: now })], { type: 'application/json' }));
  });
}
