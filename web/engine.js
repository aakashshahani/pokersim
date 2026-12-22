// The in-browser engine: the same Python game loop the server runs, executed by
// Pyodide in a Web Worker (pyworker.js), stepped from here one beat at a time.
//
// Python returns a batch of events and says what it's waiting for: "tick" (show
// these, pause, ask again), "human" (wait for the player's click) or "done". The
// pauses live here, so the worker never sleeps or blocks.
window.PokerEngine = (() => {
  const worker = new Worker("pyworker.js", { type: "module" });
  const pending = new Map();
  let nextId = 0;
  let onProgress = () => {};

  worker.onmessage = (e) => {
    const { id, ok, value, error, progress } = e.data;
    if (progress) return onProgress(progress);
    const p = pending.get(id);
    if (!p) return;
    pending.delete(id);
    ok ? p.resolve(value) : p.reject(new Error(error));
  };

  const call = (cmd, arg = "") =>
    new Promise((resolve, reject) => {
      const id = ++nextId;
      pending.set(id, { resolve, reject });
      worker.postMessage({ id, cmd, arg });
    });

  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  let paused = false;
  let run = 0;               // bumps on every new game, so an old loop stops itself
  let handler = () => {};
  let timing = { delay: 0.7, pause: 1.6 };

  async function step(myRun, move) {
    let batch = await call("advance", move ? JSON.stringify(move) : "");
    while (myRun === run) {
      const b = JSON.parse(batch);
      for (const ev of b.events) handler(ev);
      if (b.waiting !== "tick") return;      // "human": resumes in act(); "done": finished
      const last = b.events[b.events.length - 1];
      await sleep(1000 * (last.type === "commentary" ? timing.pause : timing.delay));
      while (paused && myRun === run) await sleep(100);
      if (myRun !== run) return;
      batch = await call("advance");
    }
  }

  const fail = (err) => handler({ type: "error", message: err.message || String(err) });

  return {
    onProgress(fn) { onProgress = fn; },
    ready: () => call("ready"),
    personas: async () => JSON.parse(await call("personas")),
    async start(cfg, onEvent) {
      const myRun = ++run;
      paused = false;
      handler = onEvent;
      timing = { delay: Number(cfg.delay) || 0, pause: 1.6 };
      await call("start", JSON.stringify(cfg));
      step(myRun).catch(fail);
    },
    act(move) { step(run, move).catch(fail); },
    pause() { paused = !paused; return paused; },
    stop() { run++; },
  };
})();
