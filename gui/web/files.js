// Games and positions from outside and back: files, the clipboard, and records to save.

import { Position, formatRecord } from 'jieqi-standard';
import { h } from 'jieqi-shared/web/dom.js';
import { row, segmented } from 'jieqi-shared/web/controls.js';
import { dialog, toast, toastError } from 'jieqi-shared/web/popups.js';
import { counted } from 'jieqi-shared/web/text.js';
import { VIEW_LABELS } from './jieqi.js';
import { GameTree } from './tree.js';
import { resultText } from './words.js';

const TYPES = '.jgr,.jgrl,.jps,.txt,.json';

/** What a record of each view holds. */
const WRITTEN = {
  arbiter: 'Everything, the layout included: the complete record.',
  red: 'What Red knew: Black’s captures of Red’s dark pieces are not identified.',
  black: 'What Black knew: Red’s captures of Black’s dark pieces are not identified.',
  public: 'What a spectator saw: no capture of a dark piece is identified.',
};

/** Copies `text` and says so with `done`; where the browser does not allow that, it shows the text. */
export async function copyText(text, done) {
  try {
    await navigator.clipboard.writeText(text);
    toast(done);
  } catch {
    toast(text);
  }
}

/** Saves `text` as a file, the way the browser saves its downloads. */
function download(name, text) {
  const url = URL.createObjectURL(new Blob([text], { type: 'application/json' }));
  h('a', { href: url, download: name }).click();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

/** The records in `text`: one, over any number of lines, or a collection with one in each line. */
function parseRecords(text) {
  try {
    return [JSON.parse(text)];
  } catch (err) {
    try {
      return text.split('\n').filter((line) => line.trim()).map((line) => JSON.parse(line));
    } catch {
      throw err;
    }
  }
}

/** Has one of several games chosen. Resolves with its record, or null. */
function chooseGame(records) {
  return new Promise((resolve) => {
    let chosen = null;
    const line = (record, i) => {
      const { round, red, black } = record.tags ?? {};
      return h('button', {
        onclick: () => {
          chosen = record;
          close();
        },
      }, h('span', { class: 'no' }, round ?? i + 1),
      h('span', { class: 'names' }, `${red ?? '?'} – ${black ?? '?'}`),
      h('span', { class: 'faint' }, record.result ? resultText(record.result).who : counted(record.moves?.length ?? 0, 'move')));
    };
    const close = dialog({
      title: counted(records.length, 'game'),
      body: h('div', { class: 'games-list' }, records.map(line)),
      onClose: () => resolve(chosen),
    });
  });
}

export class Files {
  constructor(app) {
    this.app = app;
  }

  /** Opens a file chosen in the browser's dialog. */
  open() {
    const input = h('input', { type: 'file', accept: TYPES, onchange: () => this.openFile(input.files[0]) });
    input.click();
  }

  async openFile(file) {
    if (file) await this.openText(await file.text(), file.name);
  }

  /** Opens what `text` holds: the record of a game, a collection of them, or a position. */
  async openText(text, name) {
    const { app } = this;
    const content = text.replace(/^\uFEFF/, '').trim();
    if (!content) return;
    try {
      if (content.startsWith('{')) {
        const records = parseRecords(content);
        const record = records.length > 1 ? await chooseGame(records) : records[0];
        if (record) app.loadRecord(record);
      } else {
        const [jps] = content.split('\n');
        app.setTree(new GameTree(Position.parse(jps.trim()), { rules: app.tree.rules.id }));
      }
    } catch (err) {
      toast(`Could not open ${name}: ${err.message}`, { error: true });
    }
  }

  async paste() {
    let text;
    try {
      text = await navigator.clipboard.readText();
    } catch {
      toast('Press Ctrl+V to paste', { error: true });
      return;
    }
    await this.openText(text, 'the clipboard');
  }

  /** The position on the board, as the view in use knows it. */
  get position() {
    const { tree } = this.app;
    return tree.viewGame(tree.current, this.app.viewFor(tree.current)).position.toJPS();
  }

  copyPosition() {
    return copyText(this.position, 'Position copied');
  }

  /** Asks whose view of the game to save, and who played, and saves its record. */
  save() {
    const { tree, players } = this.app;
    const names = players.names();
    const views = Object.keys(WRITTEN).filter((view) => view !== 'arbiter' || tree.hasLayout);
    let view = views.find((v) => !tree.recordProblem(v)) ?? views[0];
    const note = h('p');
    const describe = () => {
      const problem = tree.recordProblem(view);
      note.className = problem ? 'note bad' : 'note';
      note.textContent = problem ?? WRITTEN[view];
    };
    describe();
    const [red, black] = ['red', 'black'].map((side) => h('input', { value: tree.tags[side] || names[side] || '' }));
    const write = () => {
      try {
        const record = tree.toRecord(view, { red: red.value, black: black.value });
        const time = new Date().toISOString().slice(0, 16).replace(/[-:T]/g, '');
        download(`jieqi-${time}${view === 'arbiter' ? '' : `-${view}`}.jgr`, `${formatRecord(record)}\n`);
        return true;
      } catch (err) {
        toastError(err);
        return false;
      }
    };
    dialog({
      title: 'Save the game',
      body: h('div', { class: 'rows' },
        row('Record for', null, segmented(views.map((v) => [v, VIEW_LABELS[v]]), view, (v) => {
          view = v;
          describe();
        })),
        note,
        row('Red', null, red),
        row('Black', null, black)),
      actions: [{ label: 'Cancel' }, { label: 'Save', primary: true, onClick: write }],
    });
  }
}
