// Starting an app: the command-line flags, and a window of Edge or Chrome in
// app mode (no tabs, no address bar), so the page looks and behaves like a
// program of its own. Without either browser it opens in the default one.

import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { join } from 'node:path';

function browsers() {
  if (process.platform === 'win32') {
    const roots = [process.env['ProgramFiles(x86)'], process.env.ProgramFiles, process.env.LOCALAPPDATA].filter(Boolean);
    const out = [];
    for (const r of roots) {
      out.push(join(r, 'Microsoft', 'Edge', 'Application', 'msedge.exe'));
      out.push(join(r, 'Google', 'Chrome', 'Application', 'chrome.exe'));
    }
    return out;
  }
  if (process.platform === 'darwin') {
    return ['/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge'];
  }
  return ['/usr/bin/google-chrome', '/usr/bin/chromium', '/usr/bin/chromium-browser', '/usr/bin/microsoft-edge'];
}

/**
 * Opens `url` in an app window of `width` by `height`, at `left`, `top` if they are given. The
 * address gets ?app, which tells the page that the window is its own to size (gui/web/window.js):
 * a browser that is already running ignores the size and place asked for here.
 */
export function openAppWindow(url, { width = 1250, height = 930, left, top } = {}) {
  const exe = browsers().find((p) => existsSync(p));
  const detached = { detached: true, stdio: 'ignore', windowsHide: false };
  try {
    if (exe) {
      const app = new URL(url);
      app.searchParams.set('app', '1');
      const args = [`--app=${app}`, `--window-size=${Math.round(width)},${Math.round(height)}`];
      if (Number.isFinite(left) && Number.isFinite(top)) args.push(`--window-position=${Math.round(left)},${Math.round(top)}`);
      spawn(exe, args, detached).unref();
    } else if (process.platform === 'win32') {
      spawn('cmd', ['/c', 'start', '', url], { ...detached, windowsHide: true }).unref();
    } else {
      spawn(process.platform === 'darwin' ? 'open' : 'xdg-open', [url], detached).unref();
    }
    return true;
  } catch {
    return false;
  }
}

/**
 * Command-line flags shared by both apps: --port N, --no-open, --lan (implies --stay), --stay.
 * Any other --name=value lands in `values`, such as the GUI's --settings=FILE.
 */
export function parseFlags(argv, defaults) {
  const flags = { port: defaults.port, open: true, lan: false, stay: false, values: {} };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const pair = /^--([\w-]+)=(.*)$/s.exec(a);
    if (a === '--port') flags.port = Number(argv[++i]) || defaults.port;
    else if (a === '--no-open') flags.open = false;
    else if (a === '--lan') flags.lan = true;
    else if (a === '--stay') flags.stay = true;
    else if (pair?.[1] === 'port') flags.port = Number(pair[2]) || defaults.port;
    else if (pair) flags.values[pair[1]] = pair[2];
  }
  if (flags.lan) flags.stay = true;
  return flags;
}

/**
 * Says where the app is and opens its window at `path`. When a server of this app was running
 * already, the window opens there and this process ends.
 */
export function announce(server, { title, open, path = '', size }) {
  const url = server.url + path.replace(/^\//, '');
  if (server.existing) {
    console.log(`${title} is already running at ${server.url}`);
    if (open) openAppWindow(url, size);
    process.exit(0);
  }
  console.log(`${title}  ${server.url}`);
  if (server.lanUrl) console.log(`On this network: ${server.lanUrl}`);
  if (open) openAppWindow(url, size);
}
