// The toolbar: the menu, what can be done with the game, who plays it, and a line that says what is
// going on.

import { MOVE_LIMIT } from 'jieqi-standard';
import { h, fill } from 'jieqi-shared/web/dom.js';
import { icon, engineSideIcon } from 'jieqi-shared/web/icons.js';
import { iconButton } from 'jieqi-shared/web/controls.js';
import { menu } from 'jieqi-shared/web/popups.js';
import { timeLabel } from './clock.js';
import { openKeys, openSettings, openTime } from './dialogs.js';
import { openEngines } from './engines-dialog.js';
import { SIDES, sideLabel, turnAt } from './jieqi.js';
import { resultText } from './words.js';

/** The move limit is counted down from here. */
const LIMIT_NEAR = 100;

export class Toolbar {
  constructor(app) {
    this.app = app;
    const button = (name, title, onclick) => iconButton(icon(name), title, onclick);
    const gap = () => h('span', { class: 'sep' });
    this.edit = button('edit', 'Edit the position (E)', () => app.toggleEdit());
    this.sides = Object.keys(SIDES).map((side) => iconButton(engineSideIcon(side), '', () => app.players.toggle(side)));
    this.time = button('clock', 'Time', (e) => openTime(app, e.currentTarget));
    this.analyze = button('search', 'Analyze (Space)', () => app.engines.toggleAnalysis());
    this.now = button('zap', 'Move now (M)', () => app.players.moveNow());
    this.status = h('div', { class: 'status', role: 'status' });
    this.el = h('header', { class: 'toolbar' },
      button('menu', 'Menu', (e) => this._openMenu(e.currentTarget)), gap(),
      button('new', 'New game (N)', () => app.newGame()), this.edit, button('flip', 'Flip the board (F)', () => app.stage.flip()), gap(),
      this.sides, this.time, gap(),
      this.analyze, this.now, this.status);
  }

  _openMenu(anchor) {
    const { app } = this;
    const { engines, files } = app;
    menu(anchor, [
      { label: 'Open…', icon: icon('open'), sub: 'Ctrl O', onClick: () => files.open() },
      { label: 'Save…', icon: icon('save'), sub: 'Ctrl S', onClick: () => files.save() },
      { label: 'Copy position', icon: icon('copy'), sub: 'Ctrl C', onClick: () => files.copyPosition() },
      { label: 'Paste', icon: icon('paste'), sub: 'Ctrl V', onClick: () => files.paste() },
      'sep',
      engines.review
        ? { label: 'Stop analyzing the game', icon: icon('stop'), onClick: () => engines.endReview() }
        : {
          label: 'Analyze game', icon: icon('chart'), sub: `${app.settings.batchMs / 1000} s a move`, onClick: () => engines.startReview(),
        },
      'sep',
      { label: 'Engines…', icon: icon('engine'), onClick: () => openEngines(app) },
      { label: 'Settings…', icon: icon('sliders'), onClick: () => openSettings(app) },
      { label: 'Keys', icon: icon('help'), onClick: openKeys },
    ]);
  }

  render() {
    const { app } = this;
    const { engines, players, settings } = app;
    const editing = !!app.editor;
    Object.entries(SIDES).forEach(([side, label], i) => {
      this.sides[i].classList.toggle('on', players.byEngine[side]);
      this.sides[i].title = `${engines.slotFor(side).name} plays ${label}`;
      this.sides[i].disabled = editing;
    });
    this.edit.classList.toggle('on', editing);
    this.time.classList.toggle('on', settings.clock.on);
    this.time.title = `Time: ${timeLabel(settings)}`;
    this.analyze.classList.toggle('on', engines.analyzing);
    this.analyze.disabled = editing;
    this.now.disabled = editing || !!engines.review || !engines.slotFor(turnAt(app.tree.current)).ready;
    this.renderStatus();
  }

  renderStatus() {
    fill(this.status, this._status());
  }

  _status() {
    const { app } = this;
    const { engines, moves, players, tree } = app;
    const busy = () => h('span', { class: 'dot' });
    if (engines.review) {
      const { done, total } = engines.review;
      const stop = h('button', { class: 'btn stop-review', onclick: () => engines.endReview() }, 'Stop');
      return [busy(), `Analyzing the game · ${done} of ${total}`, stop];
    }
    if (app.editor) return 'Editing the position';
    if (moves.asking === 'You') return 'Choose the outcome of your move';
    if (moves.asking) return h('span', {}, 'Choose the outcome of ', h('b', {}, moves.asking), '’s move');
    if (players.thinking) return [busy(), h('span', {}, h('b', {}, players.thinking.slot.name), ' is thinking')];
    const node = tree.current;
    const result = players.resultAt(node);
    if (result) {
      const { who, why } = resultText(result);
      return h('span', {}, h('b', {}, who), ` · ${why}`);
    }
    const { position } = node.game;
    const { limitCount } = position;
    const forbidden = node.game.forbidden().size;
    return h('span', {}, h('b', {}, sideLabel(position.turn)), ' to move',
      node.parent && ` · round ${position.round}`,
      limitCount >= LIMIT_NEAR && ` · ${MOVE_LIMIT - limitCount} to the move limit`,
      forbidden > 0
        && h('span', { class: 'warn', title: 'Moves forbidden by the repetition rules (rule 9.8)' }, ` · ${forbidden} forbidden`));
  }
}
