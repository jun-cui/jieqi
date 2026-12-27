// Starting an app: the command-line flags, and a window of Edge or Chrome in
// app mode (no tabs, no address bar), so the page looks and behaves like a
// program of its own. Without either browser it opens in the default one.

import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { join } from 'node:path';
import { parseArgs } from 'node:util';

/** Where Edge and Chrome may be installed, in the order they are tried. */
function browsers() {
  if (process.platform === 'win32') {
    const { ProgramFiles, LOCALAPPDATA } = process.env;
    return [process.env['ProgramFiles(x86)'], ProgramFiles, LOCALAPPDATA].filter(Boolean).flatMap((dir) => [
      join(dir, 'Microsoft', 'Edge', 'Application', 'msedge.exe'),
      join(dir, 'Google', 'Chrome', 'Application', 'chrome.exe'),
    ]);
  }
  if (process.platform === 'darwin') {
    return ['Google Chrome', 'Microsoft Edge'].map((name) => `/Applications/${name}.app/Contents/MacOS/${name}`);
  }
  return ['google-chrome', 'chromium', 'chromium-browser', 'microsoft-edge'].map((name) => `/usr/bin/${name}`);
}

/** Starts a program that goes on without this one. If it cannot start, there is still the address, which is printed. */
function start(command, args, { windowsHide = false } = {}) {
  try {
    spawn(command, args, { detached: true, stdio: 'ignore', windowsHide }).on('error', () => {}).unref();
  } catch {
    // a program this system refuses to run
  }
}

/**
 * Opens `url` in an app window of `width` by `height`, at `left`, `top` if they are given. The
 * address gets ?app, which tells the page that the window is its own to size (gui/web/window.js):
 * a browser that is already running ignores the size and place asked for here.
 */
export function openAppWindow(url, { width = 1250, height = 930, left, top } = {}) {
  const browser = browsers().find((path) => existsSync(path));
  if (browser) {
    const app = new URL(url);
    app.searchParams.set('app', '1');
    const args = [`--app=${app}`, `--window-size=${Math.round(width)},${Math.round(height)}`];
    if (Number.isFinite(left) && Number.isFinite(top)) args.push(`--window-position=${Math.round(left)},${Math.round(top)}`);
    start(browser, args);
  } else if (process.platform === 'win32') {
    // To cmd an & ends the command, unless a ^ comes before it.
    start('cmd', ['/c', 'start', '', url.replaceAll('&', '^&')], { windowsHide: true });
  } else start(process.platform === 'darwin' ? 'open' : 'xdg-open', [url]);
}

/**
 * The command line of an app: --port N, --no-open, --lan (which implies --stay) and --stay. Any
 * other --name=value lands in `values`, such as the GUI's --settings=FILE.
 */
export function parseFlags(args, defaults) {
  const { port, open = true, lan = false, stay = false, ...others } = parseArgs({
    args,
    options: { port: { type: 'string' }, open: { type: 'boolean' }, lan: { type: 'boolean' }, stay: { type: 'boolean' } },
    allowNegative: true,
    strict: false,
  }).values;
  const values = Object.fromEntries(Object.entries(others).filter(([, value]) => typeof value === 'string'));
  return { port: parseInt(port, 10) || defaults.port, open, lan, stay: stay || lan, values };
}

/**
 * Says where the app is and opens its window at `path`. When a server of this app was running
 * already, the window opens there and this process ends.
 */
export function announce(server, { title, open, path = '', size }) {
  console.log(server.existing ? `${title} is already running at ${server.url}` : `${title}  ${server.url}`);
  if (server.lanUrl) console.log(`On this network: ${server.lanUrl}`);
  if (open) openAppWindow(server.url + path.replace(/^\//, ''), size);
  if (server.existing) process.exit(0);
}
