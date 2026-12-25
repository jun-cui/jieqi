// The board, drawn in SVG: a Xiangqi board with Jieqi pieces.
//
// Revealed pieces are discs with their character; dark pieces are plain discs
// in their side's color, all alike within a side (rule 1.6). Pieces slide when
// a move is played, can be dragged or clicked, and the board can show the last
// move, the selected piece's moves, jiang, and arrows for engine moves.

import { RED, BLACK, DARK, GENERAL, ROLE, colOf, rowOf, pointOf, generalInDanger } from 'jieqi-standard';
import { s } from './dom.js';

export const U = 64;
const R = 30.4;
const MX = 42;
const MY = 60;
export const W = 8 * U + 2 * MX;
export const H = 9 * U + 2 * MY;

const SIMPLIFIED = {
  [RED]: ['', '帅', '仕', '相', '马', '车', '炮', '兵'],
  [BLACK]: ['', '将', '士', '象', '马', '车', '炮', '卒'],
};
const TRADITIONAL = {
  [RED]: ['', '帥', '仕', '相', '馬', '車', '炮', '兵'],
  [BLACK]: ['', '將', '士', '象', '馬', '車', '砲', '卒'],
};
const ZH_DIGITS = ['', '一', '二', '三', '四', '五', '六', '七', '八', '九'];

/** The character of a revealed piece: `type` is a type code (1 General ... 7 Soldier). */
export function glyph(side, type, style = 'traditional') {
  return (style === 'simplified' ? SIMPLIFIED : TRADITIONAL)[side][type] ?? '';
}

/**
 * An arrow along the x axis, `len` long, its shaft `w` thick: the part of its width from `a` to the
 * far edge, where -0.5 is one edge, the whole arrow, and 0.5 the other.
 */
function arrowPath(len, w, a = -0.5) {
  const f = (x) => Number(x.toFixed(2));
  const neck = f(len - Math.min(w * 2.6, len * 0.6));
  return `M0,${f(a * w)}H${neck}V${f(a * w * 2.5)}L${f(len)},0L${neck},${f(w * 1.25)}V${f(w / 2)}H0Z`;
}

export class Board extends EventTarget {
  /**
   * @param {HTMLElement} host
   * @param {{ interactive?: boolean }} options
   */
  constructor(host, { interactive = true } = {}) {
    super();
    this.host = host;
    this.interactive = interactive;
    this.flipped = false;
    this.coords = 'files';           // files | algebraic | none
    this.glyphs = 'traditional';     // traditional | simplified
    this.showRoles = false;
    this.showLegal = true;
    this.animate = true;
    this.pos = null;
    this.legal = [];
    this.lastMove = null;
    this.peek = null;                // identity type of each dark piece, when it may be shown
    this.arrows = [];
    this.editMode = false;
    this.selected = -1;
    this.drag = null;
    this.pieces = new Map();         // point -> { node, key }
    this._build();
  }

  // ---------------------------------------------------------------- Geometry

  xy(p) {
    const c = colOf(p);
    const r = rowOf(p);
    return this.flipped ? [MX + (8 - c) * U, MY + r * U] : [MX + c * U, MY + (9 - r) * U];
  }

  pointAt(x, y) {
    let c = Math.round((x - MX) / U);
    let r = Math.round((y - MY) / U);
    if (this.flipped) c = 8 - c;
    else r = 9 - r;
    if (c < 0 || c > 8 || r < 0 || r > 9) return -1;
    const p = pointOf(c, r);
    const [px, py] = this.xy(p);
    return Math.hypot(px - x, py - y) <= U * 0.55 ? p : -1;
  }

  toSvg(clientX, clientY) {
    const m = this.svg.getScreenCTM();
    if (!m) return [0, 0];
    const pt = new DOMPoint(clientX, clientY).matrixTransform(m.inverse());
    return [pt.x, pt.y];
  }

  /** Where a point is on the screen, for placing a popover next to it. */
  screenPoint(p) {
    const [x, y] = this.xy(p);
    const m = this.svg.getScreenCTM();
    const pt = new DOMPoint(x, y).matrixTransform(m);
    return { x: pt.x, y: pt.y, r: R * m.a };
  }

  // ---------------------------------------------------------------- Drawing

  _build() {
    this.host.classList.add('board');
    this.host.style.aspectRatio = `${W} / ${H}`;
    this.svg = s('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Jieqi board' });
    this.gBoard = s('g');
    this.gMarks = s('g');
    this.gPieces = s('g');
    this.gHints = s('g');
    this.gArrows = s('g', { style: 'pointer-events: none' });
    this.gTop = s('g');
    this.svg.append(this.gBoard, this.gMarks, this.gPieces, this.gHints, this.gArrows, this.gTop);
    this.host.append(this.svg);
    this._drawBoard();
    this._bindInput();
  }

  _drawBoard() {
    const g = this.gBoard;
    g.textContent = '';
    const x0 = MX;
    const y0 = MY;
    const x1 = MX + 8 * U;
    const y1 = MY + 9 * U;
    g.append(s('rect', { x: 0, y: 0, width: W, height: H, rx: 6, class: 'bg' }));
    const lines = [];
    for (let r = 0; r < 10; r++) lines.push(`M${x0},${y0 + r * U}H${x1}`);
    for (let c = 0; c < 9; c++) {
      const x = x0 + c * U;
      if (c === 0 || c === 8) lines.push(`M${x},${y0}V${y1}`);
      else lines.push(`M${x},${y0}V${y0 + 4 * U}M${x},${y0 + 5 * U}V${y1}`);
    }
    for (const top of [0, 7]) {
      lines.push(`M${x0 + 3 * U},${y0 + top * U}L${x0 + 5 * U},${y0 + (top + 2) * U}`);
      lines.push(`M${x0 + 5 * U},${y0 + top * U}L${x0 + 3 * U},${y0 + (top + 2) * U}`);
    }
    g.append(s('path', { d: lines.join(''), class: 'grid' }));
    const f = 6;
    g.append(s('rect', { x: x0 - f, y: y0 - f, width: x1 - x0 + 2 * f, height: y1 - y0 + 2 * f, class: 'frame' }));
    // The small corner marks on the starting points of Cannons and Soldiers.
    const marks = [];
    const spots = [[1, 2], [7, 2], [1, 7], [7, 7], [0, 3], [2, 3], [4, 3], [6, 3], [8, 3], [0, 6], [2, 6], [4, 6], [6, 6], [8, 6]];
    for (const [c, r] of spots) {
      const x = x0 + c * U;
      const y = y0 + r * U;
      for (const dx of [-1, 1]) {
        if ((c === 0 && dx < 0) || (c === 8 && dx > 0)) continue;
        for (const dy of [-1, 1]) {
          const px = x + dx * 5;
          const py = y + dy * 5;
          marks.push(`M${px + dx * 10},${py}H${px}V${py + dy * 10}`);
        }
      }
    }
    g.append(s('g', { class: 'marks' }, s('path', { d: marks.join('') })));
    // The river.
    const ry = y0 + 4.5 * U;
    g.append(s('text', { x: x0 + 2 * U, y: ry, class: 'river', 'text-anchor': 'middle', 'dominant-baseline': 'central' }, '楚河'));
    g.append(s('text', { x: x0 + 6 * U, y: ry, class: 'river', 'text-anchor': 'middle', 'dominant-baseline': 'central' }, '漢界'));
    // File numbers: each side counts from its own right; Red's in Chinese numerals.
    if (this.coords !== 'none') {
      const bottom = this.flipped ? BLACK : RED;
      for (let c = 0; c < 9; c++) {
        const x = this.xy(pointOf(c, 0))[0];
        if (this.coords === 'algebraic') {
          g.append(s('text', { x, y: y1 + R + 18, class: 'coord', 'text-anchor': 'middle', 'dominant-baseline': 'central' }, 'abcdefghi'[c]));
        } else {
          for (const side of [bottom, -bottom]) {
            const n = side === RED ? 9 - c : c + 1;
            const y = side === bottom ? y1 + R + 18 : y0 - R - 17;
            g.append(s('text', { x, y, class: side === RED ? 'coord zh' : 'coord', 'text-anchor': 'middle', 'dominant-baseline': 'central' }, side === RED ? ZH_DIGITS[n] : String(n)));
          }
        }
      }
      if (this.coords === 'algebraic') {
        for (let r = 0; r < 10; r++) {
          const y = this.xy(pointOf(0, r))[1];
          g.append(s('text', { x: x0 - R - 4, y, class: 'coord', 'text-anchor': 'end', 'dominant-baseline': 'central' }, String(r)));
        }
      }
    }
  }

  _pieceNode(code, p) {
    const side = code > 0 ? RED : BLACK;
    const t = Math.abs(code);
    const dark = t === DARK;
    const node = s('g', { class: ['pc', side === RED ? 'red' : 'black', dark && 'dark'] });
    node.append(s('circle', { class: 'pc-face', r: R }));
    if (!dark) node.append(s('text', { class: 'pc-char', y: 1.5 }, glyph(side, t, this.glyphs)));
    else if (this.peek?.[p]) node.append(s('text', { class: 'pc-char peek', y: 1.5 }, glyph(side, this.peek[p], this.glyphs)));
    else if (this.showRoles && ROLE[p]) node.append(s('text', { class: 'pc-char role', y: 1.5 }, glyph(side, ROLE[p], this.glyphs)));
    return node;
  }

  _place(node, p) {
    const [x, y] = this.xy(p);
    node.style.transform = `translate(${x}px, ${y}px)`;
  }

  _key(p) {
    const code = this.pos.board[p];
    const peek = Math.abs(code) === DARK ? (this.peek?.[p] ?? 0) : 0;
    return `${code}:${peek}:${this.showRoles ? 1 : 0}:${this.glyphs}`;
  }

  _reconcile(slide) {
    if (!this.pos) {
      for (const it of this.pieces.values()) it.node.remove();
      this.pieces.clear();
      return;
    }
    const b = this.pos.board;
    for (const [p, it] of [...this.pieces]) {
      if (!b[p] || it.key !== this._key(p)) {
        it.node.remove();
        this.pieces.delete(p);
      }
    }
    for (let p = 0; p < 90; p++) {
      if (!b[p] || this.pieces.has(p)) continue;
      const node = this._pieceNode(b[p], p);
      const item = { node, key: this._key(p) };
      if (slide && slide.to === p && this.animate) {
        this._place(node, slide.from);
        this.gPieces.append(node);
        node.getBoundingClientRect();
        node.style.transition = 'transform 110ms ease-out';
        this._place(node, p);
        node.addEventListener('transitionend', () => {
          node.style.transition = '';
        }, { once: true });
      } else {
        this._place(node, p);
        this.gPieces.append(node);
      }
      this.pieces.set(p, item);
    }
    for (const [p, it] of this.pieces) it.node.classList.toggle('own', Math.sign(b[p]) === this.pos.turn);
  }

  _drawMarks() {
    const g = this.gMarks;
    g.textContent = '';
    if (!this.pos || this.editMode) return;
    if (this.lastMove) {
      const [fx, fy] = this.xy(this.lastMove.from);
      g.append(s('circle', { cx: fx, cy: fy, r: 5.5, class: 'last-from' }));
      const [tx, ty] = this.xy(this.lastMove.to);
      const a = R + 4;
      const l = 9;
      const d = [[-1, -1], [1, -1], [-1, 1], [1, 1]]
        .map(([sx, sy]) => `M${tx + sx * a},${ty + sy * (a - l)}V${ty + sy * a}H${tx + sx * (a - l)}`).join('');
      g.append(s('path', { d, class: 'last' }));
    }
    const side = this.pos.turn;
    if (generalInDanger(this.pos.board, side)) {
      const gp = this.pos.board.indexOf(side * GENERAL);
      if (gp >= 0) {
        const [x, y] = this.xy(gp);
        g.append(s('circle', { cx: x, cy: y, r: R + 4, class: 'jiang' }));
      }
    }
  }

  _drawHints() {
    const g = this.gHints;
    g.textContent = '';
    if (!this.pos || this.editMode || this.selected < 0) return;
    const [x, y] = this.xy(this.selected);
    g.append(s('circle', { cx: x, cy: y, r: R + 3, class: 'sel' }));
    if (!this.showLegal) return;
    for (const m of this.legal) {
      if ((m & 127) !== this.selected) continue;
      const to = m >> 7;
      const [tx, ty] = this.xy(to);
      g.append(this.pos.board[to] ? s('circle', { cx: tx, cy: ty, r: R + 3, class: 'cap' }) : s('circle', { cx: tx, cy: ty, r: 7, class: 'dot' }));
    }
  }

  _drawArrows() {
    const g = this.gArrows;
    g.textContent = '';
    if (this.editMode || !this.pos) return;
    for (const { from, to, colors, width = 9.5 } of this.arrows) {
      const [x1, y1] = this.xy(from);
      const [x2, y2] = this.xy(to);
      const d = Math.hypot(x2 - x1, y2 - y1);
      if (d < 1) continue;
      // A one-point move is short: start it from the piece's middle so that the shaft shows.
      const start = d > U * 1.2 ? R * 0.5 : R * 0.1;
      const len = d - start - (this.pos.board[to] ? R * 0.55 : 4);
      const angle = (Math.atan2(y2 - y1, x2 - x1) * 180) / Math.PI;
      // Each color is drawn over the rest of the width of those before it, so no gap shows between two.
      g.append(s('g', { class: 'arrow', transform: `translate(${x1} ${y1}) rotate(${angle}) translate(${start} 0)` },
        colors.length > 1 ? s('path', { d: arrowPath(len, width), class: 'edge' }) : null,
        colors.map((c, i) => s('path', { d: arrowPath(len, width, i / colors.length - 0.5), class: c }))));
    }
  }

  // ---------------------------------------------------------------- State

  setOptions(o) {
    let board = false;
    let pieces = false;
    if ('flipped' in o && o.flipped !== this.flipped) {
      this.flipped = !!o.flipped;
      board = true;
    }
    if ('coords' in o && o.coords !== this.coords) {
      this.coords = o.coords;
      board = true;
    }
    for (const k of ['glyphs', 'showRoles']) {
      if (k in o && o[k] !== this[k]) {
        this[k] = o[k];
        pieces = true;
      }
    }
    if ('showLegal' in o) this.showLegal = !!o.showLegal;
    if ('animate' in o) this.animate = !!o.animate;
    if (board) this._drawBoard();
    if (board || pieces) {
      for (const it of this.pieces.values()) it.node.remove();
      this.pieces.clear();
      this._reconcile(null);
    }
    this._drawMarks();
    this._drawHints();
    this._drawArrows();
  }

  /**
   * Show a position.
   * @param pos        a Position (only board and turn are read)
   * @param o.legal    the moves that may be played now (encoded), or [] for none
   * @param o.lastMove { from, to } to mark
   * @param o.slide    { from, to } to animate (the move just played)
   * @param o.peek     identity type per point for dark pieces that may be shown
   */
  setPosition(pos, { legal = [], lastMove = null, slide = null, peek = null } = {}) {
    if (this.drag) this._cancelDrag();
    this.pos = pos;
    this.legal = this.interactive ? legal : [];
    this.lastMove = lastMove;
    this.peek = peek;
    this.selected = -1;
    this.host.classList.toggle('movable', this.legal.length > 0);
    this._reconcile(slide);
    this._drawMarks();
    this._drawHints();
    this._drawArrows();
  }

  /**
   * Arrows, the first at the bottom: [{ from, to, colors, width }]. `colors` are classes of
   * base.css, c0 to c3; an arrow with several has a stripe in each, inside a white edge.
   */
  setArrows(arrows) {
    this.arrows = arrows ?? [];
    this._drawArrows();
  }

  setEditMode(on) {
    this.editMode = !!on;
    this.selected = -1;
    this.host.classList.toggle('editing', this.editMode);
    this._drawMarks();
    this._drawHints();
    this._drawArrows();
  }

  // ---------------------------------------------------------------- Input

  _bindInput() {
    this.svg.addEventListener('pointerdown', (e) => this._down(e));
    this.svg.addEventListener('pointermove', (e) => this._move(e));
    this.svg.addEventListener('pointerup', (e) => this._up(e));
    this.svg.addEventListener('pointercancel', () => this._cancelDrag());
    this.svg.addEventListener('contextmenu', (e) => {
      e.preventDefault();
      const p = this.pointAt(...this.toSvg(e.clientX, e.clientY));
      if (this.editMode) this._emit('edit-click', { point: p, button: 2 });
      else {
        this.selected = -1;
        this._drawHints();
      }
    });
  }

  _emit(type, detail) {
    this.dispatchEvent(new CustomEvent(type, { detail }));
  }

  _canPick(p) {
    if (!this.pos || p < 0 || !this.pos.board[p]) return false;
    if (this.editMode) return true;
    return this.legal.some((m) => (m & 127) === p);
  }

  _isTarget(from, to) {
    return this.legal.some((m) => (m & 127) === from && m >> 7 === to);
  }

  _down(e) {
    if (e.button !== 0 || (!this.interactive && !this.editMode)) return;
    const [x, y] = this.toSvg(e.clientX, e.clientY);
    const p = this.pointAt(x, y);
    if (this.editMode) {
      if (p >= 0 && this.pos?.board[p]) {
        this.drag = { from: p, x, y, active: false, id: e.pointerId, edit: true };
        this.svg.setPointerCapture(e.pointerId);
      } else this._emit('edit-click', { point: p, button: 0 });
      return;
    }
    if (this.selected >= 0 && p >= 0 && this._isTarget(this.selected, p)) {
      const from = this.selected;
      this.selected = -1;
      this._drawHints();
      this._emit('move', { from, to: p });
      return;
    }
    if (this._canPick(p)) {
      this.selected = p;
      this._drawHints();
      this.drag = { from: p, x, y, active: false, id: e.pointerId };
      this.svg.setPointerCapture(e.pointerId);
    } else if (this.selected >= 0) {
      this.selected = -1;
      this._drawHints();
    }
  }

  _move(e) {
    const d = this.drag;
    if (!d) return;
    const [x, y] = this.toSvg(e.clientX, e.clientY);
    if (!d.active && Math.hypot(x - d.x, y - d.y) > 6) {
      d.active = true;
      d.node = this.pieces.get(d.from)?.node;
      if (d.node) {
        d.node.classList.add('dragging');
        d.node.style.transition = '';
        this.gTop.append(d.node);
      }
    }
    if (d.active && d.node) d.node.style.transform = `translate(${x}px, ${y}px) scale(1.08)`;
  }

  _up(e) {
    const d = this.drag;
    if (!d) return;
    this.drag = null;
    try {
      this.svg.releasePointerCapture(d.id);
    } catch {
      // released already
    }
    const p = this.pointAt(...this.toSvg(e.clientX, e.clientY));
    if (d.node) {
      d.node.classList.remove('dragging');
      this.gPieces.append(d.node);
      this._place(d.node, d.from);
    }
    if (d.edit) {
      if (!d.active) this._emit('edit-click', { point: d.from, button: 0 });
      else this._emit('edit-drag', { from: d.from, to: p });
      return;
    }
    if (d.active && p >= 0 && p !== d.from && this._isTarget(d.from, p)) {
      this.selected = -1;
      this._drawHints();
      // Dropped: the piece is already where it goes, so it does not slide there again.
      this._emit('move', { from: d.from, to: p, dropped: true });
    }
  }

  _cancelDrag() {
    const d = this.drag;
    this.drag = null;
    if (d?.node) {
      d.node.classList.remove('dragging');
      this.gPieces.append(d.node);
      this._place(d.node, d.from);
    }
  }
}
