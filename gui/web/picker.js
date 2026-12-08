// Choosing a move's outcome when the app does not know the layout: what the
// moving dark piece turns out to be (with the pool odds, spec 8), and what a
// captured dark piece was, or "?" when it was not told.

import { UNKNOWN, sideName } from 'jieqi-standard';
import { h, popover, closePopover } from '/shared/dom.js';
import { glyph } from '/shared/board.js';
import { drawIdentity } from './tree.js';

/**
 * Ask for the outcome of a move. `info` is AnalysisTree.outcomeInfo(). Resolves with
 * { reveal, captured } (type codes, captured may be UNKNOWN), or null if dismissed.
 */
export function pickOutcome(app, info, { to, who = 'You' }) {
  return new Promise((resolve) => {
    const choice = { reveal: info.reveal ? 0 : null, captured: info.capture ? 0 : null };
    let done = false;
    const finish = (value) => {
      if (done) return;
      done = true;
      closePopover();
      resolve(value);
    };
    const check = () => {
      if (choice.reveal !== 0 && choice.captured !== 0) finish({ reveal: choice.reveal ?? 0, captured: choice.captured ?? 0 });
    };
    const style = app.settings.glyphs;
    const section = (title, opt, key, allowUnknown) => {
      const buttons = [];
      // A button that chooses `value`; the letter is its key.
      const button = (letter, value, attrs, ...content) => {
        const b = h('button', {
          ...attrs,
          onclick: () => {
            choice[key] = value;
            for (const x of buttons) x.style.outline = '';
            b.style.outline = '2px solid var(--accent)';
            check();
          },
        }, ...content);
        b.dataset.letter = letter;
        buttons.push(b);
      };
      for (const o of opt.options) {
        const dealt = o.type === opt.default;
        button(o.letter, o.type, {
          class: ['opt', sideName(opt.side), dealt && 'dealt'],
          title: `${o.letter}: ${o.count} of ${opt.total}${dealt ? ', as dealt' : ''}`,
        }, h('span', { class: 'g' }, glyph(opt.side, o.type, style)), h('span', { class: 'p' }, `${o.count}/${opt.total}`));
      }
      if (allowUnknown) {
        button('?', UNKNOWN, { class: 'opt', title: 'Not told (?)' }, h('span', { class: 'g q' }, '?'), h('span', { class: 'p' }, 'not told'));
      }
      return { el: h('div', {}, h('h4', {}, title), h('div', { class: 'opts' }, buttons)), buttons };
    };
    const parts = [];
    let revealSec = null;
    let captureSec = null;
    if (info.reveal) {
      revealSec = section(`${who === 'You' ? 'Revealed as' : `${who} revealed`}`, info.reveal, 'reveal', false);
      parts.push(revealSec.el);
    }
    if (info.capture) {
      captureSec = section('The captured piece was', info.capture, 'captured', info.capture.allowUnknown);
      parts.push(captureSec.el);
    }
    const random = h('button', {
      class: 'btn',
      onclick: () => {
        if (info.reveal && !choice.reveal) choice.reveal = drawIdentity(info.reveal);
        if (info.capture && !choice.captured) choice.captured = drawIdentity(info.capture);
        check();
      },
    }, 'Random');
    const dealtHint = info.reveal?.default || info.capture?.default;
    parts.push(h('div', { class: 'foot' }, h('span', { class: 'faint' }, dealtHint ? 'Enter: as dealt (marked)' : 'Keys: A E H R C S, ? for not told'), random));
    const box = h('div', { class: 'picker' }, parts);
    const pt = app.board.screenPoint(to);
    // An engine's move waits for its outcome: a click elsewhere does not drop it (Escape does).
    popover({ x: pt.x - 110, y: pt.y + pt.r }, box, { onClose: () => finish(null), modal: who !== 'You' });
    // Letters pick, in the reveal section first.
    const onKey = (e) => {
      if (done) {
        document.removeEventListener('keydown', onKey, true);
        return;
      }
      if (e.key === 'Enter' && dealtHint) {
        e.preventDefault();
        e.stopPropagation();
        if (info.reveal && !choice.reveal) choice.reveal = info.reveal.default;
        if (info.capture && !choice.captured) choice.captured = info.capture.default;
        check();
        return;
      }
      const k = e.key.length === 1 ? e.key.toUpperCase() : '';
      if (!k) return;
      const target = (info.reveal && !choice.reveal) ? revealSec : captureSec;
      const b = target?.buttons.find((x) => x.dataset.letter === k);
      if (b) {
        e.preventDefault();
        e.stopPropagation();
        b.click();
      }
    };
    document.addEventListener('keydown', onKey, true);
    // A section with one possibility is already decided.
    if (info.reveal?.options.length === 1) choice.reveal = info.reveal.options[0].type;
    if (info.capture && info.capture.options.length === 1 && !info.capture.allowUnknown) choice.captured = info.capture.options[0].type;
    check();
  });
}
