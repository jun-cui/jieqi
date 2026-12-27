// Building a page: elements, and what they hold.

const SVG_NS = 'http://www.w3.org/2000/svg';

function setAttributes(el, attrs) {
  for (const [name, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (name === 'class') el.setAttribute('class', Array.isArray(value) ? value.filter(Boolean).join(' ') : value);
    else if (name === 'style') Object.assign(el.style, value);
    else if (name === 'value' || name === 'checked') el[name] = value;
    else if (name.startsWith('on')) el.addEventListener(name.slice(2), value);
    else el.setAttribute(name, value === true ? '' : value);
  }
}

/** The children given, with lists of them opened up. What is not there (null, undefined, false, '') is left out. */
const given = (children) => children.flat(Infinity).filter((c) => c || c === 0);

/** An HTML element: h('div', { class: ['x', on && 'on'], onclick }, child, …), where a child is an element or text. */
export function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  setAttributes(el, attrs);
  el.append(...given(children));
  return el;
}

/** An SVG element, given as h's. */
export function s(tag, attrs = {}, ...children) {
  const el = document.createElementNS(SVG_NS, tag);
  setAttributes(el, attrs);
  el.append(...given(children));
  return el;
}

/** Replaces what an element holds. */
export function fill(el, ...children) {
  el.replaceChildren(...given(children));
  return el;
}

/**
 * Gives an element these children in this order, without touching those already in place. An open
 * dropdown, the focus, or a click that is only half done is lost when its element is taken off the
 * page, even if it is put back at once, so what is drawn again and again is drawn with this.
 */
export function arrange(el, ...children) {
  const want = given(children);
  const keep = new Set(want);
  for (const c of [...el.childNodes]) if (!keep.has(c)) c.remove();
  let at = el.firstChild;
  for (const c of want) {
    if (c === at) at = at.nextSibling;
    else el.insertBefore(c, at);
  }
  return el;
}

/** Shows the page, and with it the title bar of its window, in the 'light' or the 'dark' theme, or in the system's. */
export function setTheme(theme) {
  const own = theme === 'light' || theme === 'dark' ? theme : null;
  document.documentElement.style.colorScheme = own ?? '';
  for (const meta of document.querySelectorAll('meta[name="theme-color"]')) {
    const { scheme } = meta.dataset;
    meta.media = own ? (scheme === own ? 'all' : 'not all') : `(prefers-color-scheme: ${scheme})`;
  }
}
