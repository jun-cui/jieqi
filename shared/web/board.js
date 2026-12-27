// The board, drawn in SVG: a Xiangqi board with Jieqi pieces.
//
// Revealed pieces are discs with their character; dark pieces are plain discs
// in their side's color, all alike within a side (rule 1.6). Pieces slide when
// a move is played and can be dragged or clicked, and the board can show the
// last move, the selected piece's moves, jiang, and arrows for engine moves.

import {
  RED, BLACK, DARK, POINTS, ROLE, COLUMN_LETTERS, belongsTo, colOf, rowOf, pointOf, sideName, moveFrom, moveTo, findGeneral,
  generalInDanger, lineNumber,
} from 'jieqi-standard';
import { h, s, fill } from './dom.js';

/** Between two lines, and the radius of a piece. */
const GAP = 64;
const R = 30.4;
/** From the edge to the first line: beside the board, and over and under it. */
const LEFT = 42;
const TOP = 60;
const RIGHT = LEFT + 8 * GAP;
const BOTTOM = TOP + 9 * GAP;
const WIDTH = RIGHT + LEFT;
const HEIGHT = BOTTOM + TOP;
/** How far a piece is pulled before it counts as dragged. */
const DRAG = 6;

const GLYPHS = {
  traditional: { [RED]: ' 帥仕相馬車炮兵', [BLACK]: ' 將士象馬車砲卒' },
  simplified: { [RED]: ' 帅仕相马车炮兵', [BLACK]: ' 将士象马车炮卒' },
};
const CHINESE_DIGITS = ' 一二三四五六七八九';

/** The character of a revealed piece of `side`: `type` is a type code (1 General ... 7 Soldier). */
export const glyph = (side, type, style = 'traditional') => GLYPHS[style][side][type];

/** Everything on the board that never changes: its lines, the starting points' corner marks, the river. */
function drawBoard() {
  const x = (col) => LEFT + col * GAP;
  const y = (row) => TOP + row * GAP;
  const lines = [];
  for (let row = 0; row < 10; row++) lines.push(`M${LEFT},${y(row)}H${RIGHT}`);
  for (let col = 1; col < 8; col++) lines.push(`M${x(col)},${TOP}V${y(4)}M${x(col)},${y(5)}V${BOTTOM}`);
  lines.push(`M${LEFT},${TOP}V${BOTTOM}M${RIGHT},${TOP}V${BOTTOM}`);
  for (const row of [0, 7]) lines.push(`M${x(3)},${y(row)}L${x(5)},${y(row + 2)}M${x(5)},${y(row)}L${x(3)},${y(row + 2)}`);

  const marks = [];
  const cannons = [1, 7].flatMap((col) => [2, 7].map((row) => [col, row]));
  const soldiers = [0, 2, 4, 6, 8].flatMap((col) => [3, 6].map((row) => [col, row]));
  for (const [col, row] of [...cannons, ...soldiers]) {
    for (const dx of [-1, 1]) {
      if (col + dx < 0 || col + dx > 8) continue;
      for (const dy of [-1, 1]) marks.push(`M${x(col) + dx * 15},${y(row) + dy * 5}h${dx * -10}v${dy * 10}`);
    }
  }
  const edge = 6;
  return [
    s('rect', { width: WIDTH, height: HEIGHT, rx: 6, class: 'bg' }),
    s('path', { d: lines.join(''), class: 'grid' }),
    s('rect', { x: LEFT - edge, y: TOP - edge, width: RIGHT - LEFT + 2 * edge, height: BOTTOM - TOP + 2 * edge, class: 'frame' }),
    s('path', { d: marks.join(''), class: 'marks' }),
    s('text', { x: x(2), y: y(4.5), class: 'river' }, '楚河'),
    s('text', { x: x(6), y: y(4.5), class: 'river' }, '漢界'),
  ];
}

/**
 * An arrow along the x axis, `length` long, its shaft `width` thick: the part of its width from
 * `from` to the far edge, where -0.5 is one edge, the whole arrow, and 0.5 the other.
 */
function arrowPath(length, width, from = -0.5) {
  const f = (x) => Number(x.toFixed(2));
  const neck = f(length - Math.min(width * 2.6, length * 0.6));
  return `M0,${f(from * width)}H${neck}V${f(from * width * 2.5)}L${f(length)},0L${neck},${f(width * 1.25)}V${f(width / 2)}H0Z`;
}

/**
 * The events of a board: 'move' { from, to, dropped } for a move made on it, and in edit mode
 * 'edit-click' { point, button } and 'edit-drag' { from, to }, where -1 is off the board.
 */
export class Board extends EventTarget {
  /** @param {{ interactive?: boolean }} options  whether moves can be made on it */
  constructor({ interactive = true } = {}) {
    super();
    this.interactive = interactive;
    // How it looks (setOptions)
    this.flipped = false;
    this.coords = 'files';           // the columns' numbers; 'algebraic' for a0; or 'none'
    this.glyphs = 'traditional';     // or 'simplified'
    this.showRoles = false;
    this.showLegal = true;
    this.animate = true;
    // What it shows (setPosition, setArrows, setEditMode)
    this.pos = null;
    this.legal = [];
    this.lastMove = null;
    this.peek = null;                // the identity of each dark piece, when it may be shown
    this.arrows = [];
    this.editing = false;
    // What the user is doing
    this.selected = -1;
    this.drag = null;                // { from, x, y, node (once it is under way) }
    this.pieces = new Map();         // point -> { node, looks }

    this.gCoords = s('g');
    this.gMarks = s('g');
    this.gPieces = s('g');
    this.gHints = s('g');
    this.gArrows = s('g', { class: 'arrows' });
    this.gDragged = s('g');
    this.svg = s('svg', { viewBox: `0 0 ${WIDTH} ${HEIGHT}`, role: 'img', 'aria-label': 'Jieqi board' },
      drawBoard(), this.gCoords, this.gMarks, this.gPieces, this.gHints, this.gArrows, this.gDragged);
    this.el = h('div', { class: 'board', style: { aspectRatio: `${WIDTH} / ${HEIGHT}` } }, this.svg);
    this._drawCoords();
    this._bindInput();
  }

  // ---------------------------------------------------------------- Geometry

  /** Where a point is in the drawing. */
  _xy(p) {
    const [col, row] = this.flipped ? [8 - colOf(p), rowOf(p)] : [colOf(p), 9 - rowOf(p)];
    return [LEFT + col * GAP, TOP + row * GAP];
  }

  /** Where the pointer is in the drawing. */
  _pointer(e) {
    const { x, y } = new DOMPoint(e.clientX, e.clientY).matrixTransform(this.svg.getScreenCTM().inverse());
    return [x, y];
  }

  /** The point at a place in the drawing, or -1 if it is not near one. */
  _pointAt([x, y]) {
    const col = Math.round((x - LEFT) / GAP);
    const row = Math.round((y - TOP) / GAP);
    if (col < 0 || col > 8 || row < 0 || row > 9) return -1;
    const p = this.flipped ? pointOf(8 - col, row) : pointOf(col, 9 - row);
    const [px, py] = this._xy(p);
    return Math.hypot(px - x, py - y) <= GAP * 0.55 ? p : -1;
  }

  /** Where a piece on `p` is on the screen, as a rectangle. */
  screenRect(p) {
    const matrix = this.svg.getScreenCTM();
    const { x, y } = new DOMPoint(...this._xy(p)).matrixTransform(matrix);
    const r = R * matrix.a;
    return new DOMRect(x - r, y - r, 2 * r, 2 * r);
  }

  // ---------------------------------------------------------------- Drawing

  /** The columns' numbers, which each side counts from its own right, Red's in Chinese; or letters and row numbers. */
  _drawCoords() {
    const over = TOP - R - 17;
    const under = BOTTOM + R + 18;
    const texts = [];
    for (let col = 0; col < 9 && this.coords !== 'none'; col++) {
      const [x] = this._xy(pointOf(col, 0));
      if (this.coords === 'algebraic') texts.push(s('text', { x, y: under, class: 'coord' }, COLUMN_LETTERS[col]));
      else {
        texts.push(s('text', { x, y: this.flipped ? over : under, class: 'coord zh' }, CHINESE_DIGITS[lineNumber(RED, col)]));
        texts.push(s('text', { x, y: this.flipped ? under : over, class: 'coord' }, lineNumber(BLACK, col)));
      }
    }
    for (let row = 0; row < 10 && this.coords === 'algebraic'; row++) {
      texts.push(s('text', { x: LEFT - R - 4, y: this._xy(pointOf(0, row))[1], class: 'coord left' }, row));
    }
    fill(this.gCoords, texts);
  }

  _place(node, p) {
    const [x, y] = this._xy(p);
    node.style.transform = `translate(${x}px, ${y}px)`;
  }

  /** What stands on `p`: the character it shows, with the class of one that is not on the piece itself. */
  _look(p) {
    const piece = this.pos.board[p];
    const side = Math.sign(piece);
    const dark = Math.abs(piece) === DARK;
    const type = dark ? (this.peek?.[p] || (this.showRoles && ROLE[p])) : Math.abs(piece);
    return {
      class: ['pc', sideName(side), dark && 'dark'],
      char: type ? glyph(side, type, this.glyphs) : '',
      charClass: ['pc-char', dark && (this.peek?.[p] ? 'peek' : 'role')],
    };
  }

  _drawPieces(slide) {
    const { board, turn } = this.pos;
    for (let p = 0; p < POINTS; p++) {
      const look = board[p] ? this._look(p) : null;
      const looks = JSON.stringify(look);
      const shown = this.pieces.get(p);
      if (shown?.looks === looks) continue;
      shown?.node.remove();
      this.pieces.delete(p);
      if (!look) continue;
      const char = look.char && s('text', { class: look.charClass, y: 1.5 }, look.char);
      const node = s('g', { class: look.class }, s('circle', { class: 'pc-face', r: R }), char);
      this.pieces.set(p, { node, looks });
      this.gPieces.append(node);
      if (slide?.to === p && this.animate) this._slide(node, slide.from, p);
      else this._place(node, p);
    }
    for (const [p, { node }] of this.pieces) node.classList.toggle('own', belongsTo(board[p], turn));
  }

  _slide(node, from, to) {
    this._place(node, from);
    node.getBoundingClientRect(); // starts from there
    node.style.transition = 'transform 110ms ease-out';
    node.addEventListener('transitionend', () => {
      node.style.transition = '';
    }, { once: true });
    this._place(node, to);
  }

  /** The last move, and the General that is under jiang. */
  _drawMarks() {
    const marks = [];
    if (this.pos && !this.editing) {
      if (this.lastMove) {
        const [fromX, fromY] = this._xy(this.lastMove.from);
        const [x, y] = this._xy(this.lastMove.to);
        const a = R + 4;
        const corners = [[-1, -1], [1, -1], [-1, 1], [1, 1]].map(([dx, dy]) => `M${x + dx * a},${y + dy * (a - 9)}v${dy * 9}h${dx * -9}`);
        marks.push(s('circle', { cx: fromX, cy: fromY, r: 5.5, class: 'last-from' }), s('path', { d: corners.join(''), class: 'last' }));
      }
      const { board, turn } = this.pos;
      const general = findGeneral(board, turn);
      if (general >= 0 && generalInDanger(board, turn)) marks.push(this._ring(general, R + 4, 'jiang'));
    }
    fill(this.gMarks, marks);
  }

  _ring(p, r, className) {
    const [cx, cy] = this._xy(p);
    return s('circle', { cx, cy, r, class: className });
  }

  /** The selected piece and where it may go. */
  _drawHints() {
    const hints = [];
    if (this.selected >= 0) {
      hints.push(this._ring(this.selected, R + 3, 'sel'));
      for (const m of this.showLegal ? this.legal : []) {
        if (moveFrom(m) !== this.selected) continue;
        const to = moveTo(m);
        hints.push(this.pos.board[to] ? this._ring(to, R + 3, 'cap') : this._ring(to, 7, 'dot'));
      }
    }
    fill(this.gHints, hints);
  }

  _drawArrows() {
    fill(this.gArrows, this.pos && !this.editing && this.arrows.map((arrow) => this._arrow(arrow)));
  }

  _arrow({ from, to, colors, width = 9.5 }) {
    const [x, y] = this._xy(from);
    const [toX, toY] = this._xy(to);
    const distance = Math.hypot(toX - x, toY - y);
    // A one-point move is short: it starts near the piece's middle so that the shaft shows.
    const start = distance > GAP * 1.2 ? R * 0.5 : R * 0.1;
    const length = distance - start - (this.pos.board[to] ? R * 0.55 : 4);
    const angle = (Math.atan2(toY - y, toX - x) * 180) / Math.PI;
    // Each color is drawn over the rest of the width of those before it, so no gap shows between two.
    return s('g', { transform: `translate(${x} ${y}) rotate(${angle}) translate(${start} 0)` },
      colors.length > 1 && s('path', { d: arrowPath(length, width), class: 'edge' }),
      colors.map((c, i) => s('path', { d: arrowPath(length, width, i / colors.length - 0.5), class: c })));
  }

  // ---------------------------------------------------------------- What it shows

  /** Changes how the board looks: any of flipped, coords, glyphs, showRoles, showLegal, animate. */
  setOptions(options) {
    const changed = (...names) => names.some((name) => name in options && options[name] !== this[name]);
    const [turned, renumbered, redrawn] = [changed('flipped'), changed('flipped', 'coords'), changed('glyphs', 'showRoles')];
    this._endDrag();
    Object.assign(this, options);
    if (renumbered) this._drawCoords();
    if (turned) for (const [p, { node }] of this.pieces) this._place(node, p);
    if (redrawn && this.pos) this._drawPieces();
    this._drawMarks();
    this._drawHints();
    this._drawArrows();
  }

  /**
   * Shows a position.
   * @param pos        a Position (only board and turn are read)
   * @param o.legal    the moves that may be played now (encoded), or [] for none
   * @param o.lastMove { from, to } to mark
   * @param o.slide    { from, to } to animate (the move just played)
   * @param o.peek     the identity on each point with a dark piece, where it may be shown
   */
  setPosition(pos, { legal = [], lastMove = null, slide = null, peek = null } = {}) {
    this._endDrag();
    this.pos = pos;
    this.legal = this.interactive ? legal : [];
    this.lastMove = lastMove;
    this.peek = peek;
    this.selected = -1;
    this.el.classList.toggle('movable', this.legal.length > 0);
    this._drawPieces(slide);
    this._drawMarks();
    this._drawHints();
    this._drawArrows();
  }

  /**
   * Arrows, the first at the bottom: [{ from, to, colors, width }]. `colors` are classes of
   * base.css, c0 to c3; an arrow with several has a stripe in each, inside a white edge.
   */
  setArrows(arrows) {
    this.arrows = arrows;
    this._drawArrows();
  }

  /** In edit mode any piece can be dragged anywhere, and clicks are reported. */
  setEditMode(on) {
    this.editing = on;
    this._select(-1);
    this.el.classList.toggle('editing', on);
    this._drawMarks();
    this._drawArrows();
  }

  // ---------------------------------------------------------------- Input

  _bindInput() {
    this.svg.addEventListener('pointerdown', (e) => this._down(e));
    this.svg.addEventListener('pointermove', (e) => this._move(e));
    this.svg.addEventListener('pointerup', (e) => this._up(e));
    this.svg.addEventListener('pointercancel', () => this._endDrag());
    this.svg.addEventListener('contextmenu', (e) => {
      e.preventDefault();
      if (this.editing) this._emit('edit-click', { point: this._pointAt(this._pointer(e)), button: 2 });
      else this._select(-1);
    });
  }

  _emit(type, detail) {
    this.dispatchEvent(new CustomEvent(type, { detail }));
  }

  _select(p) {
    this.selected = p;
    this._drawHints();
  }

  _canMove(from, to) {
    return this.legal.some((m) => moveFrom(m) === from && (to === undefined || moveTo(m) === to));
  }

  _down(e) {
    if (e.button !== 0 || !this.interactive) return;
    const at = this._pointer(e);
    const p = this._pointAt(at);
    if (this.editing) {
      if (p >= 0 && this.pos.board[p]) this._startDrag(p, at, e);
      else this._emit('edit-click', { point: p, button: 0 });
    } else if (this.selected >= 0 && this._canMove(this.selected, p)) {
      const from = this.selected;
      this._select(-1);
      this._emit('move', { from, to: p, dropped: false });
    } else if (this._canMove(p)) {
      this._select(p);
      this._startDrag(p, at, e);
    } else this._select(-1);
  }

  _startDrag(from, [x, y], e) {
    this.drag = { from, x, y, node: null };
    this.svg.setPointerCapture(e.pointerId);
  }

  _move(e) {
    const { drag } = this;
    if (!drag) return;
    const [x, y] = this._pointer(e);
    if (!drag.node) {
      if (Math.hypot(x - drag.x, y - drag.y) <= DRAG) return;
      drag.node = this.pieces.get(drag.from).node;
      drag.node.classList.add('dragging');
      drag.node.style.transition = '';
      this.gDragged.append(drag.node);
    }
    drag.node.style.transform = `translate(${x}px, ${y}px) scale(1.08)`;
  }

  _up(e) {
    const { drag } = this;
    if (!drag) return;
    this._endDrag();
    const { from, node } = drag;
    const to = this._pointAt(this._pointer(e));
    if (this.editing) {
      if (node) this._emit('edit-drag', { from, to });
      else this._emit('edit-click', { point: from, button: 0 });
    } else if (node && this._canMove(from, to)) {
      this._select(-1);
      // The piece is already where it goes, so it does not slide there again.
      this._emit('move', { from, to, dropped: true });
    }
  }

  /** The piece goes back to its point; what the user did with it decides what comes next. */
  _endDrag() {
    const { drag } = this;
    this.drag = null;
    if (!drag?.node) return;
    drag.node.classList.remove('dragging');
    this.gPieces.append(drag.node);
    this._place(drag.node, drag.from);
  }
}
