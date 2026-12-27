// The keys, and what is copied, pasted and dropped on the page.

import { dialogOpen, popoverOpen, toast } from 'jieqi-shared/web/popups.js';

/** Whether an event is not for the game: a dialog is open, or something is being typed. */
const isElsewhere = (e) => dialogOpen() || !!e.target.closest?.('input, textarea, select');

export function bindKeys(app) {
  const { engines, files, moves, players, stage } = app;
  /** Goes through the game by hand, which ends playing it through. */
  const going = (go) => () => {
    moves.stopPlayThrough();
    go();
  };
  const keys = {
    ArrowLeft: going(() => moves.back()),
    ArrowRight: going(() => moves.forward()),
    ArrowUp: going(() => moves.toVariation(-1)),
    ArrowDown: going(() => moves.toVariation(1)),
    Home: going(() => moves.toStart()),
    End: going(() => moves.toEnd()),
    ' ': () => engines.toggleAnalysis(),
    m: () => players.moveNow(),
    f: () => stage.flip(),
    e: () => app.toggleEdit(),
    n: () => app.newGame(),
    Delete: () => moves.remove(app.tree.current),
    Escape: going(() => engines.endReview()),
  };
  const keysWithCtrl = { o: () => files.open(), s: () => files.save() };

  document.addEventListener('keydown', (e) => {
    if (isElsewhere(e) || popoverOpen() || e.altKey) return;
    const act = (e.ctrlKey || e.metaKey ? keysWithCtrl : keys)[e.key.length > 1 ? e.key : e.key.toLowerCase()];
    if (!act) return;
    e.preventDefault();
    act();
  });

  document.addEventListener('copy', (e) => {
    if (isElsewhere(e) || String(getSelection())) return;
    e.preventDefault();
    e.clipboardData.setData('text/plain', files.position);
    toast('Position copied');
  });
  document.addEventListener('paste', (e) => {
    const text = e.clipboardData.getData('text');
    if (isElsewhere(e) || !text) return;
    e.preventDefault();
    if (app.editor) app.editor.load(text);
    else files.openText(text, 'the clipboard');
  });

  document.addEventListener('dragover', (e) => e.preventDefault());
  document.addEventListener('drop', (e) => {
    e.preventDefault();
    if (!isElsewhere(e)) files.openFile(e.dataTransfer.files[0]);
  });
}
