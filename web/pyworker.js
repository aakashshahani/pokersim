// Runs pokersim inside Pyodide (CPython compiled to WebAssembly), off the page's
// main thread. pokersim.zip (next to this file) holds the package and its two
// pure-Python dependencies, so nothing is fetched from PyPI at run time.
// A module worker: this Pyodide release's classic loader doesn't run under
// importScripts, its ES-module build does.
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";

let py = null;
let session = null;

const booting = (async () => {
  self.postMessage({ progress: "Loading Python, a few seconds the first time" });
  py = await loadPyodide({ indexURL: PYODIDE });
  self.postMessage({ progress: "Loading the game engine" });
  const zip = await (await fetch("pokersim.zip")).arrayBuffer();
  py.unpackArchive(zip, "zip");
  py.runPython("import pokersim.browser");
  self.postMessage({ progress: "ready" });
})();

self.onmessage = async (e) => {
  const { id, cmd, arg } = e.data;
  try {
    await booting;
    const B = py.pyimport("pokersim.browser");
    let value = true;
    if (cmd === "personas") value = B.personas_json();
    else if (cmd === "start") {
      if (session) session.destroy();
      session = B.start_json(arg);
    } else if (cmd === "advance") {
      if (!session) throw new Error("no game running");
      value = session.advance_json(arg);
    }
    self.postMessage({ id, ok: true, value });
  } catch (err) {
    self.postMessage({ id, ok: false, error: String((err && err.message) || err) });
  }
};
