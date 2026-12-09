"""Build the static site: the live table with the engine running in the browser.

Copies the web table, switches it to in-browser mode, and packs the pokersim
package into pokersim.zip for Pyodide to unpack. The result in site_dist/ is plain
static files, deployable anywhere (it's on Vercel).

    python scripts/build_site.py            # writes site_dist/
    python -m http.server -d site_dist 8080  # try it locally
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
OUT = ROOT / "site_dist"

# The engine's two dependencies, both pure-Python and MIT-licensed. They're bundled
# into the site rather than installed from PyPI on every visit, so the page doesn't
# depend on PyPI being up (or on not being rate-limited by it) and loads faster.
# The versions come from the exact pins in pyproject.toml, the ones the tests run on.
BUNDLED_PACKAGES = ("pokerkit", "treys")


def bundled_pins() -> list[str]:
    deps = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    pins = [d.replace(" ", "") for d in deps if d.split("==")[0].strip() in BUNDLED_PACKAGES]
    if len(pins) != len(BUNDLED_PACKAGES) or not all("==" in p for p in pins):
        raise SystemExit(f"pyproject.toml must pin {', '.join(BUNDLED_PACKAGES)} exactly (==), got {pins}")
    return pins

# The server needs FastAPI, which the browser doesn't have; nothing else is excluded
# (LangGraph-based modules are only imported on demand and never are in the browser).
EXCLUDE = {"server.py"}

DESCRIPTION = ("A poker table of AI agents running entirely in your browser: the Python engine, "
               "compiled to WebAssembly with Pyodide. Watch the bots or take a seat.")
OG_DESCRIPTION = ("The real Python engine, running in your browser. Watch bots with different "
                  "strategies play, or sit down against them with a coach.")
HEAD = "\n".join([
    f'<meta name="description" content="{DESCRIPTION}" />',
    '<meta property="og:title" content="pokersim: AI agents at the poker table" />',
    f'<meta property="og:description" content="{OG_DESCRIPTION}" />',
    '<meta property="og:image" content="og.png" />',
    '<meta name="twitter:card" content="summary_large_image" />',
]) + "\n"


def build() -> Path:
    # Empty the folder rather than deleting it: on Windows a process with the folder
    # open (a local preview server) would make removing the folder itself fail.
    OUT.mkdir(exist_ok=True)
    for child in OUT.iterdir():
        shutil.rmtree(child) if child.is_dir() else child.unlink()

    html = (WEB / "index.html").read_text(encoding="utf-8")
    html = html.replace("<title>pokersim</title>", "<title>pokersim: AI agents at the poker table</title>\n" + HEAD, 1)
    marker = "<script>"
    i = html.index(marker)
    html = html[:i] + '<script>window.POKERSIM_BROWSER=true</script>\n<script src="engine.js"></script>\n' + html[i:]
    (OUT / "index.html").write_text(html, encoding="utf-8")

    for name in ("engine.js", "pyworker.js"):
        shutil.copy(WEB / name, OUT / name)
    og = ROOT / "docs" / "table.png"
    if og.exists():
        shutil.copy(og, OUT / "og.png")

    with zipfile.ZipFile(OUT / "pokersim.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted((ROOT / "pokersim").rglob("*.py")):
            if path.name in EXCLUDE or "__pycache__" in path.parts:
                continue
            z.write(path, path.relative_to(ROOT).as_posix())
        _bundle_wheels(z)

    (OUT / "vercel.json").write_text(json.dumps({
        "headers": [
            {"source": "/(.*)", "headers": [
                {"key": "X-Content-Type-Options", "value": "nosniff"},
                {"key": "Referrer-Policy", "value": "strict-origin-when-cross-origin"},
            ]},
        ],
    }, indent=2), encoding="utf-8")
    return OUT


def _bundle_wheels(z: zipfile.ZipFile) -> None:
    """Copy the dependencies' packages (and their licence files) into the zip."""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, "-m", "pip", "download", "--quiet", "--no-deps",
                        "--only-binary=:all:", "-d", tmp, *bundled_pins()], check=True)
        for wheel in sorted(Path(tmp).glob("*.whl")):
            with zipfile.ZipFile(wheel) as w:
                for name in w.namelist():
                    info = name.split("/", 1)[0]
                    is_meta = info.endswith(".dist-info")
                    if is_meta and "LICENSE" not in name.upper():
                        continue
                    z.writestr(name, w.read(name))


if __name__ == "__main__":
    out = build()
    files = sorted(p.name for p in out.iterdir())
    print(f"built {out}: {', '.join(files)}")
