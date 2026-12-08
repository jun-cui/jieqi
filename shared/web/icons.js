// Line icons, drawn on a 24-unit grid with round ends.

const PATHS = {
  menu: '<path d="M4 7h16M4 12h16M4 17h16"/>',
  new: '<path d="M6 3h8l4 4v14H6z"/><path d="M14 3v4h4M12 11v6M9 14h6"/>',
  edit: '<path d="M4 20h4L19 9l-4-4L4 16z"/><path d="M13.5 6.5l4 4"/>',
  flip: '<path d="M7 20V4M3.5 7.5L7 4l3.5 3.5M17 4v16M13.5 16.5L17 20l3.5-3.5"/>',
  search: '<circle cx="10.5" cy="10.5" r="6"/><path d="M15 15l5 5"/>',
  zap: '<path d="M13 2.5L5 13.5h6l-1 8 8-11h-6z"/>',
  sliders: '<path d="M4 7h9M17 7h3M4 17h3M11 17h9"/><circle cx="15" cy="7" r="2"/><circle cx="9" cy="17" r="2"/>',
  x: '<path d="M6 6l12 12M18 6L6 18"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  minus: '<path d="M5 12h14"/>',
  play: '<path d="M8 5.5v13l10.5-6.5z" fill="currentColor"/>',
  pause: '<path d="M8.5 5.5v13M15.5 5.5v13"/>',
  stop: '<rect x="6.5" y="6.5" width="11" height="11" rx="1.5" fill="currentColor"/>',
  first: '<path d="M6 5.5v13M18 6l-8.5 6 8.5 6z"/>',
  prev: '<path d="M15 5.5L8.5 12l6.5 6.5"/>',
  next: '<path d="M9 5.5l6.5 6.5L9 18.5"/>',
  last: '<path d="M18 5.5v13M6 6l8.5 6L6 18z"/>',
  dfirst: '<path d="M11.5 6l-6 6 6 6M18.5 6l-6 6 6 6"/>',
  dlast: '<path d="M12.5 6l6 6-6 6M5.5 6l6 6-6 6"/>',
  copy: '<rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V5a1 1 0 00-1-1H5a1 1 0 00-1 1v10a1 1 0 001 1h3"/>',
  paste: '<path d="M9 4h6v3H9zM9 5.5H6v15h12v-15h-3"/>',
  download: '<path d="M12 4v11M7.5 10.5L12 15l4.5-4.5M5 20h14"/>',
  open: '<path d="M3.5 6.5h6l2 2h9v10.5h-17z"/>',
  save: '<path d="M5 4h11l3 3v13H5z"/><path d="M8 4v5h7V4M8 20v-6h8v6"/>',
  chart: '<path d="M4 19.5h16M6.5 15.5l4-5 3 3 4.5-6"/>',
  trash: '<path d="M5 7h14M10 4h4M7 7l1 13h8l1-13"/>',
  eye: '<path d="M2.5 12S6 5.5 12 5.5 21.5 12 21.5 12 18 18.5 12 18.5 2.5 12 2.5 12z"/><circle cx="12" cy="12" r="2.8"/>',
  swap: '<path d="M5 8.5h14l-3.5-3.5M19 15.5H5l3.5 3.5"/>',
  external: '<path d="M14 4h6v6M20 4l-8.5 8.5M18 14v6H4V6h6"/>',
  check: '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
  dots: '<circle cx="6" cy="12" r="1.3" fill="currentColor"/><circle cx="12" cy="12" r="1.3" fill="currentColor"/><circle cx="18" cy="12" r="1.3" fill="currentColor"/>',
  engine: '<rect x="3" y="4.5" width="18" height="12" rx="2"/><path d="M8.5 20h7M12 16.5V20"/>',
  info: '<circle cx="12" cy="12" r="8.5"/><path d="M12 11v5.5M12 7.6v.2"/>',
  undo: '<path d="M9 14L4.5 9.5 9 5"/><path d="M4.5 9.5H15a5 5 0 010 10h-3"/>',
  restart: '<path d="M4.5 12a7.5 7.5 0 107.5-7.5H9"/><path d="M11.5 1.5L8.5 4.5l3 3"/>',
  board: '<rect x="4" y="3.5" width="16" height="17" rx="1.5"/><path d="M4 12h16M12 3.5v6M12 14.5v6M9 3.5l6 4.5M15 3.5L9 8"/>',
  list: '<path d="M9 6.5h11M9 12h11M9 17.5h11M4.5 6.5h.5M4.5 12h.5M4.5 17.5h.5"/>',
  trophy: '<path d="M8 4.5h8v5a4 4 0 01-8 0zM8 6.5H4.5a3 3 0 003.6 3.6M16 6.5h3.5a3 3 0 01-3.6 3.6M12 13.5v3M8.5 20h7M10 16.5h4v3.5h-4z"/>',
  clock: '<circle cx="12" cy="12" r="8.5"/><path d="M12 7.5V12l3 2"/>',
  folder: '<path d="M3.5 6.5h6l2 2h9v10.5h-17z"/>',
  help: '<circle cx="12" cy="12" r="8.5"/><path d="M9.6 9.5a2.5 2.5 0 114 2c-1 .6-1.6 1.2-1.6 2.3M12 16.8v.2"/>',
};

/** An icon element, or its markup with `{ html: true }`. */
export function icon(name, { size = null, html = false } = {}) {
  const markup = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"${size ? ` width="${size}" height="${size}"` : ''}>${PATHS[name] ?? ''}</svg>`;
  if (html) return markup;
  const t = document.createElement('template');
  t.innerHTML = markup;
  return t.content.firstChild;
}

/** "Engine plays Red/Black": a screen in that side's color, as in the phone apps. */
export function engineSideIcon(side) {
  const color = side === 'red' ? 'var(--piece-red)' : 'var(--icon-black)';
  const t = document.createElement('template');
  t.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="${color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="4" width="18" height="12.5" rx="2"/><path d="M8.5 20h7M12 16.5V20"/><circle cx="12" cy="10.25" r="3.4" fill="${color}" stroke="none"/></svg>`;
  return t.content.firstChild;
}
