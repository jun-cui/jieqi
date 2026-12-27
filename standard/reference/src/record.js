// Jieqi Game Records, JGR (spec 5): creating, validating, redacting, and
// verifying records, and checking sealed shuffles once they are opened.

import { Position } from './position.js';
import { Game, parseRuleset, viewCode, viewKnowsCapture, reasonsFor, OUTCOMES, RULE_REASONS } from './game.js';
import { parseMoveCode, formatMoveCode, UNKNOWN } from './moves.js';
import { verifyCommitment, seededLayout } from './shuffle.js';

const FORMAT = 'jgr';
export const VIEWS = ['arbiter', 'red', 'black', 'public'];
const RECORD_FIELDS = ['format', 'rules', 'view', 'tags', 'start', 'shuffle', 'moves', 'annotations', 'result'];
const SHUFFLE_FIELDS = ['commitment', 'layout', 'salt', 'seed'];
const RESULT_FIELDS = ['outcome', 'reason', 'by', 'note'];
const SNAKE_CASE = /^[a-z][a-z0-9_]*$/;

/** The views a record of each view can be redacted to, itself included (spec 5, section 4.2). */
export const NARROWER = {
  arbiter: ['arbiter', 'red', 'black', 'public'],
  red: ['red', 'public'],
  black: ['black', 'public'],
  public: ['public'],
};

export class RecordError extends Error {
  constructor(message) {
    super(message);
    this.name = 'RecordError';
  }
}

/** Build a record of `game` as `view` sees it. */
export function createRecord(game, { view = 'arbiter', tags = {}, shuffle, annotations = [] } = {}) {
  if (!VIEWS.includes(view)) throw new RecordError(`unknown view "${view}"`);
  const { outcome, reason, by, note } = game.result ?? {};
  return ordered({
    format: FORMAT,
    rules: game.rules.id,
    view,
    tags: { ...tags },
    start: game.start.toJPS(),
    shuffle: visibleShuffle(shuffle, view),
    moves: game.history.map((entry) => viewCode(entry, view, game.rules)),
    // An annotation without a visibility is private to the arbiter (safe by default).
    annotations: visibleAnnotations(annotations, view, 'arbiter'),
    result: game.result ? { outcome, reason, ...(by && { by }), ...(note && { note }) } : undefined,
  });
}

/** Derive a narrower view from a record (spec 5, section 4.3). */
export function redactRecord(record, view) {
  if (!VIEWS.includes(view)) throw new RecordError(`unknown view "${view}"`);
  if (!NARROWER[record.view]?.includes(view)) {
    throw new RecordError(`a ${record.view} record cannot be redacted to the ${view} view`);
  }
  const rules = parseRuleset(record.rules);
  const first = Position.parse(record.start).turn;
  return ordered({
    ...record,
    view,
    tags: { ...record.tags },
    shuffle: visibleShuffle(record.shuffle, view),
    moves: record.moves.map((code, i) => {
      const m = parseMoveCode(code);
      const capturer = i % 2 === 0 ? first : -first;
      if (m.captured > 0 && !viewKnowsCapture(view, capturer, rules)) m.captured = UNKNOWN;
      return formatMoveCode(m);
    }),
    annotations: visibleAnnotations(record.annotations, view, record.view),
  });
}

/** What `view` may see of a shuffle: the arbiter all of it, the others its commitment, if there is one. */
function visibleShuffle(shuffle, view) {
  if (shuffle && view === 'arbiter') return { ...shuffle };
  return shuffle?.commitment === undefined ? undefined : { commitment: shuffle.commitment };
}

/** The annotations `view` may see, if any. Those without a visibility have `defaultVisibility`. */
function visibleAnnotations(annotations = [], view, defaultVisibility) {
  const visible = annotations.filter((a) => NARROWER[view].includes(a.visibility ?? defaultVisibility));
  return visible.length ? visible.map((a) => ({ ...a })) : undefined;
}

/** A record with its fields in the order of spec 5, section 3, less those that are undefined. */
function ordered(record) {
  const fields = new Set([...RECORD_FIELDS, ...Object.keys(record)]);
  return Object.fromEntries([...fields].filter((k) => record[k] !== undefined).map((k) => [k, record[k]]));
}

/** The starting position of a record: an arbiter's comes with the layout. */
export function recordStart(record) {
  const start = Position.parse(record.start);
  return record.view === 'arbiter' ? start.setLayout(record.shuffle.layout) : start;
}

/**
 * Validate a record completely: structure, a replay under the rules, what
 * the view may contain, the result, and the shuffle if it has been opened.
 * Returns { ok, errors, game }; `game` is null if the record cannot be replayed.
 */
export function validateRecord(record) {
  const errors = [];
  let game = null;
  try {
    checkShape(record, errors);
    checkShuffle(record, errors);
    game = attempt('start', () => new Game(recordStart(record), { rules: record.rules }));
    checkMoves(record, game, errors);
    checkResult(record.result, game.result, errors);
    checkAnnotations(record, errors);
  } catch (e) {
    // Something without which the rest cannot be checked.
    if (!(e instanceof RecordError)) throw e;
    errors.push(e.message);
    game = null;
  }
  return { ok: errors.length === 0, errors, game };
}

/** The result of `read`, or a RecordError that says where in the record it failed. */
function attempt(where, read) {
  try {
    return read();
  } catch (e) {
    throw new RecordError(`${where}: ${e.message}`);
  }
}

/** The members of the record and their types, as far as the other checks rely on them. */
function checkShape(record, errors) {
  const isObject = (value) => typeof value === 'object' && value !== null && !Array.isArray(value);
  if (!isObject(record)) throw new RecordError('a record must be a JSON object');
  if (record.format !== FORMAT) throw new RecordError(`"format" must be "${FORMAT}"`);
  attempt('rules', () => parseRuleset(record.rules));
  if (!VIEWS.includes(record.view)) throw new RecordError(`"view" must be one of ${VIEWS.join(', ')}`);
  if (typeof record.start !== 'string' || record.start.split(' ').length !== 6) {
    throw new RecordError('"start" must be a JPS with exactly 6 fields (the layout belongs in "shuffle")');
  }
  if (!Array.isArray(record.moves)) throw new RecordError('"moves" must be an array of move codes');
  const { tags = {}, shuffle = {}, annotations = [], result = {} } = record;
  for (const [name, member] of Object.entries({ tags, shuffle, result })) {
    if (!isObject(member)) throw new RecordError(`"${name}" must be an object`);
  }
  if (!Array.isArray(annotations) || !annotations.every(isObject)) {
    throw new RecordError('"annotations" must be an array of objects');
  }
  const unknown = (object, fields) => Object.keys(object).filter((k) => !fields.includes(k));
  for (const k of unknown(record, RECORD_FIELDS)) {
    errors.push(`unknown field "${k}": extensions belong in "tags" or in annotations`);
  }
  for (const k of unknown(shuffle, SHUFFLE_FIELDS)) errors.push(`unknown shuffle member "${k}"`);
  for (const k of unknown(result, RESULT_FIELDS)) errors.push(`unknown result member "${k}"`);
  for (const [k, v] of Object.entries(tags)) {
    if (!SNAKE_CASE.test(k)) errors.push(`tag name "${k}" must be lower_snake_case`);
    if (typeof v !== 'string') errors.push(`tag "${k}" must be a string`);
  }
}

/** The shuffle: what a view may hold of it, and in an arbiter record that it is genuine. */
function checkShuffle({ view, start, shuffle = {} }, errors) {
  const { commitment, layout, salt, seed } = shuffle;
  if (commitment !== undefined && !/^sha256:[0-9a-f]{64}$/.test(commitment)) {
    errors.push('shuffle.commitment must be "sha256:" and 64 hex digits');
  }
  if (salt !== undefined && !/^[0-9a-f]{64}$/.test(salt)) {
    errors.push('shuffle.salt must be 64 lowercase hex digits');
  }
  if (view !== 'arbiter') {
    if (layout !== undefined || salt !== undefined || seed !== undefined) {
      throw new RecordError('only an arbiter record may contain the layout, salt, or seed; '
        + 'a record with an open shuffle is an arbiter record');
    }
    return;
  }
  if (typeof layout !== 'string') throw new RecordError('an arbiter record must give shuffle.layout');
  const pos = attempt('start', () => Position.parse(start));
  attempt('shuffle.layout', () => pos.setLayout(layout));
  if (seed !== undefined && attempt('shuffle.seed', () => seededLayout(pos, seed)) !== layout) {
    errors.push('shuffle.layout is not the layout that shuffle.seed produces');
  }
  // Neither can be checked without the other.
  if (salt !== undefined && commitment !== undefined && !verifyCommitment(commitment, pos.boardField(), layout, salt)) {
    errors.push('the sealed shuffle does not verify: the commitment does not match board, layout, and salt');
  }
}

/** Play the record's moves on `game`: each must be legal and say exactly what the view knows. */
function checkMoves({ view, moves }, game, errors) {
  for (const [i, code] of moves.entries()) {
    const where = `move ${i + 1} (${code})`;
    const m = attempt(where, () => parseMoveCode(code));
    if (game.result) throw new RecordError(`${where} comes after the game ended (${game.result.reason})`);
    if (m.captured !== 0) {
      const knows = viewKnowsCapture(view, game.turn, game.rules);
      if (knows && m.captured === UNKNOWN) {
        errors.push(`${where}: the ${view} view knows this capture disclosure, so it must be written`);
      }
      if (!knows && m.captured !== UNKNOWN) {
        errors.push(`${where}: the ${view} view cannot know this capture disclosure; write ":?"`);
      }
    }
    const entry = attempt(where, () => game.play(m));
    if (view === 'arbiter' && entry.code !== code) {
      errors.push(`${where}: arbiter records must spell out every outcome (${entry.code})`);
    }
  }
}

/** The result the record claims, against the one the board decided. */
function checkResult(claimed, decided, errors) {
  if (claimed === undefined) {
    if (decided) errors.push(`the game ended by ${decided.reason}; the record must give the result`);
    return;
  }
  const { outcome, reason, by } = claimed;
  if (!OUTCOMES.includes(outcome)) {
    errors.push(`result.outcome must be one of ${OUTCOMES.join(', ')}`);
    return;
  }
  if (!reasonsFor(outcome).has(reason)) errors.push(`"${reason}" is not a reason for ${outcome}`);
  if (decided) {
    if (decided.outcome !== outcome || decided.reason !== reason) {
      errors.push(`the board says ${decided.outcome} by ${decided.reason}, but the record says ${outcome} by ${reason}`);
    }
  } else if (RULE_REASONS.has(reason)) {
    errors.push(`the record claims ${reason}, but the final position does not show it`);
  } else if (reason === 'adjudication' && !by) {
    errors.push('an adjudicated result must say who adjudicated (result.by)');
  }
}

/** Where the annotations stand, and that none is meant for a wider view than the record's. */
function checkAnnotations({ view, moves, annotations = [] }, errors) {
  for (const [i, { after, visibility = view, ...rest }] of annotations.entries()) {
    const where = `annotation ${i + 1}`;
    if (!Number.isInteger(after) || after < 0 || after > moves.length) {
      errors.push(`${where}: "after" must be an integer from 0 to ${moves.length}`);
    }
    if (!NARROWER[view].includes(visibility)) {
      errors.push(`${where}: a ${view} record cannot hold ${visibility} annotations`);
    }
    for (const k of Object.keys(rest)) {
      if (!SNAKE_CASE.test(k)) errors.push(`${where}: member name "${k}" must be lower_snake_case`);
    }
  }
}

/**
 * Check a non-arbiter record against a shuffle the arbiter has opened
 * (spec 6, section 5): the commitment must match, and every reveal and every
 * disclosed capture in the record must agree with the layout.
 */
export function verifyOpenedShuffle(record, layout, salt) {
  const problems = [];
  const start = Position.parse(record.start);
  const commitment = record.shuffle?.commitment;
  if (!commitment) problems.push('the record has no commitment to check against');
  else if (!verifyCommitment(commitment, start.boardField(), layout, salt)) {
    problems.push('the commitment does not match this layout and salt');
  }
  try {
    attempt('layout', () => start.setLayout(layout));
    const game = new Game(start, { rules: record.rules });
    for (const [i, code] of record.moves.entries()) {
      const m = parseMoveCode(code);
      if (m.captured === UNKNOWN) m.captured = 0;
      attempt(`move ${i + 1} (${code})`, () => game.play(m));
    }
  } catch (e) {
    if (!(e instanceof RecordError)) throw e;
    problems.push(e.message);
  }
  return { ok: problems.length === 0, problems };
}

/** Serialize a record as readable JSON: two-space indent, moves wrapped ten to a line. */
export function formatRecord(record) {
  const members = Object.entries(ordered(record)).map(([name, value]) => {
    let body = JSON.stringify(value, null, 2).replace(/\n/g, '\n  ');
    if (name === 'moves' && value.length) {
      const rows = [];
      for (let i = 0; i < value.length; i += 10) {
        rows.push(`    ${value.slice(i, i + 10).map((code) => JSON.stringify(code)).join(', ')}`);
      }
      body = `[\n${rows.join(',\n')}\n  ]`;
    }
    return `  ${JSON.stringify(name)}: ${body}`;
  });
  return `{\n${members.join(',\n')}\n}\n`;
}
