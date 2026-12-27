// A match as the page knows it: what the server sent, and what it has told of it since.

const byIndex = (a, b) => a.index - b.index;

export class MatchInfo {
  /** @param {object} match  as the server sends it (arena/match.js, `snapshot`) */
  constructor({ id, created, config, results, live, ...status }) {
    this.id = id;
    this.created = created;
    this.config = config;
    this.results = results;
    this.setStatus(status);
    this.setLive(live);
  }

  setStatus({ state, busy = false, verdict, error, elapsedMs }) {
    Object.assign(this, { state, busy, verdict, error, elapsedMs, toldAt: performance.now() });
  }

  /** The games in progress, the first of them first, each with the moment `since` its side to move has been thinking. */
  setLive(games) {
    const now = performance.now();
    this.live = games.map((game) => ({ ...game, since: now - game.thinkingMs })).sort(byIndex);
  }

  addResult(result) {
    this.results.push(result);
    this.results.sort(byIndex);
    this.live = this.live.filter(({ index }) => index !== result.index);
  }

  /** The server is gone, and has taken the match with it. It can be continued from the last game that was told. */
  drop() {
    if (!this.busy) return;
    this.setStatus({ ...this, state: 'stopped', busy: false });
    this.live = [];
  }

  /** How long it has been played by now, in ms. */
  get playedMs() {
    return this.elapsedMs + (this.busy ? performance.now() - this.toldAt : 0);
  }

  /** The name of engine 'A' or 'B'. */
  nameOf(key) {
    return this.config.engines.find((engine) => engine.key === key).name;
  }
}
