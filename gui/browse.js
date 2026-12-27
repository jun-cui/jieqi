// Windows' own Open dialog, for choosing a file on the computer the server runs on.

import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { join } from 'node:path';
import { ROOT } from '../shared/server/files.js';

/** What can be chosen, and the folder the dialog begins in. */
const KINDS = {
  network: { title: 'Choose a network', filter: 'Networks (*.jnn)|*.jnn|All files (*.*)|*.*', folder: join(ROOT, 'runs') },
  program: { title: 'Choose an engine program', filter: 'Programs (*.exe)|*.exe|All files (*.*)|*.*', folder: join(ROOT, 'engines') },
};

/** The dialog belongs to a window of its own outside the screen, which keeps it in front of the app. */
const SCRIPT = `
$ProgressPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Add-Type -AssemblyName System.Windows.Forms
$owner = New-Object System.Windows.Forms.Form
$owner.TopMost = $true; $owner.ShowInTaskbar = $false; $owner.StartPosition = 'Manual'
$owner.Location = New-Object System.Drawing.Point(-3000, -3000); $owner.Size = New-Object System.Drawing.Size(1, 1)
$owner.Show(); $owner.Activate()
$dialog = New-Object System.Windows.Forms.OpenFileDialog
$dialog.Title = $env:JQ_TITLE; $dialog.Filter = $env:JQ_FILTER; $dialog.InitialDirectory = $env:JQ_FOLDER
if ($dialog.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) { [Console]::Out.Write($dialog.FileName) }
$owner.Close()
`;

/** Has a file of `kind`, 'network' or 'program', chosen, from `folder` on if it exists. Gives its path, or null if none is. */
export function browse(kind, folder) {
  const what = KINDS[kind];
  if (!what) throw new Error(`"${kind}" is nothing to browse for`);
  return new Promise((resolve, reject) => {
    const script = Buffer.from(SCRIPT, 'utf16le').toString('base64');
    const dialog = spawn('powershell.exe', ['-NoProfile', '-NonInteractive', '-STA', '-EncodedCommand', script], {
      env: { ...process.env, JQ_TITLE: what.title, JQ_FILTER: what.filter, JQ_FOLDER: existsSync(folder) ? folder : what.folder },
      // Its stderr is not read, so it must not be a pipe: PowerShell's progress records would fill
      // it and block the dialog before it opens.
      stdio: ['ignore', 'pipe', 'ignore'],
      windowsHide: true,
    });
    let path = '';
    dialog.stdout.setEncoding('utf8').on('data', (text) => {
      path += text;
    });
    dialog.on('error', (err) => reject(new Error(`could not open the dialog: ${err.message}`)));
    dialog.on('close', () => resolve(path.trim() || null));
  });
}
