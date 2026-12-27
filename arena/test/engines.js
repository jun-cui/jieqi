// Engines to test the arena with.

import { BASELINE } from '../../shared/server/engines.js';

/** The standard's small engine. */
export const baseline = { command: process.execPath, args: [BASELINE] };

/** An engine that greets and is ready, and answers `go` with the JavaScript `onGo`, where `m` is the message and `send` answers. */
export function scripted(onGo, { onOther = '', rules = ['jieqi'] } = {}) {
  const hello = { type: 'hello', protocol: 'jep', engine: { name: 'scripted' }, rules, views: ['red', 'black'] };
  const program = `
    const send = (m) => console.log(JSON.stringify(m));
    require('readline').createInterface({ input: process.stdin }).on('line', (line) => {
      const m = JSON.parse(line);
      if (m.type === 'hello') send(${JSON.stringify(hello)});
      else if (m.type === 'ping') send({ type: 'pong', id: m.id });
      else if (m.type === 'quit') process.exit(0);
      else if (m.type === 'go') { ${onGo} }
      else { ${onOther} }
    });`;
  return { command: process.execPath, args: ['-e', program] };
}

/** Settings for quick games between two baselines, and `more`. */
export const quick = ({ options = {}, ...more } = {}) => ({
  engines: ['a', 'b'].map((id) => ({ id, name: id.toUpperCase(), options: { depth: 1, ...options } })),
  limits: { kind: 'depth', depth: 1 },
  maxMoves: 40,
  ...more,
});
