// The options of a UCI engine as JEP options (spec 7, section 5.3), and the commands that set them.

/** Options a host is not shown: the bridge sets them itself, or they mean nothing in JEP. */
const HIDDEN = new Set(['MultiPV', 'Ponder', 'UCI_AnalyseMode', 'UCI_ShowWDL', 'UCI_Chess960']);

/** The JEP kind of each UCI type. */
const KINDS = { spin: 'integer', check: 'boolean', combo: 'choice', string: 'string', button: 'action' };

/**
 * A UCI option line: { name, type, default, min, max, vars }, each where the line has it, or null if
 * it is none. Names and string values may hold spaces; a word is a keyword only where UCI puts one.
 */
export function parseOption(line) {
  const [, name, type, rest] = /^option\s+name\s+(.+?)\s+type\s+(\S+)\s*(.*)$/.exec(line) ?? [];
  if (!name) return null;
  const option = { name, type, vars: [] };
  const words = rest.split(/\s+/);
  // "default" is a keyword once: AB-JChess's ChaseRule offers a choice named "default".
  const isKeyword = (word) => ['min', 'max', 'var'].includes(word) || (word === 'default' && option.default === undefined);
  for (let i = 0; i < words.length;) {
    const keyword = words[i++];
    if (keyword === 'default') option.default = '';
    const value = [];
    while (i < words.length && !isKeyword(words[i])) value.push(words[i++]);
    const text = value.join(' ');
    if (keyword === 'default') option.default = text === '<empty>' ? '' : text;
    else if (keyword === 'var') option.vars.push(text);
    else if (keyword === 'min' || keyword === 'max') option[keyword] = Number(text);
  }
  return option;
}

/** The JEP name (lower_snake_case) of a UCI option; Threads and Hash take their reserved names. */
export function jepOptionName(uciName) {
  if (uciName === 'Threads') return 'threads';
  if (uciName === 'Hash') return 'hash_mb';
  const snake = uciName
    .replace(/([a-z0-9])([A-Z])/g, '$1_$2')
    .replace(/([A-Z]+)([A-Z][a-z])/g, '$1_$2')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '');
  return /^[a-z]/.test(snake) ? snake : `x_${snake}`;
}

/** The options a host may set, by JEP names that are unlike each other and `taken`: Map(name -> option). */
export function namedOptions(options, taken) {
  const named = new Map();
  for (const option of options) {
    if (HIDDEN.has(option.name) || !KINDS[option.type]) continue;
    const base = jepOptionName(option.name);
    let name = base;
    for (let n = 2; named.has(name) || name === taken; n++) name = `${base}_${n}`;
    named.set(name, option);
  }
  return named;
}

/** The JEP option_spec of a UCI option under its JEP name. */
export function jepOptionSpec(name, { name: label, type, default: usual = '', min, max, vars }) {
  const spec = { name, kind: KINDS[type], label };
  switch (type) {
    case 'spin': return { ...spec, default: Number(usual), min, max };
    case 'check': return { ...spec, default: usual === 'true' };
    case 'combo': return { ...spec, default: usual, choices: vars };
    case 'string': return { ...spec, default: usual };
    default: return spec;
  }
}

/** The setoption command that gives a UCI option a JEP value; throws if it cannot have that value. */
export function setOptionCommand({ name, type, min = -Infinity, max = Infinity, vars }, value) {
  const refuse = (why) => {
    throw new Error(`${name} ${why}`);
  };
  const text = String(value ?? '').trim();
  switch (type) {
    case 'spin':
      if (!/^-?\d+$/.test(text)) refuse('needs a whole number');
      if (Number(text) < min || Number(text) > max) refuse(`must be from ${min} to ${max}`);
      break;
    case 'check':
      if (text !== 'true' && text !== 'false') refuse('needs true or false');
      break;
    case 'combo':
      if (!vars.includes(text)) refuse(`must be one of ${vars.join(', ')}`);
      break;
    case 'string':
      if (/[\r\n]/.test(text)) refuse('cannot hold a line break');
      break;
    case 'button':
      return `setoption name ${name}`;
    default:
      refuse(`has the type "${type}", which the bridge does not know`);
  }
  return `setoption name ${name} value ${text || '<empty>'}`;
}
