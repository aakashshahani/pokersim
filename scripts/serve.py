"""Launch the live web table.

    pip install -e ".[web]"      # or: pip install fastapi "uvicorn[standard]"
    python scripts/serve.py
    # then open http://localhost:8000

Requires the web extra (FastAPI + uvicorn). The game plays in the browser; drive local
models by setting the engine to e.g. ollama:llama3.2:3b in the controls.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import uvicorn
except ImportError:
    raise SystemExit('the web extra is needed: pip install -e ".[web]"') from None


if __name__ == "__main__":
    uvicorn.run("pokersim.server:app", host="127.0.0.1", port=8000, reload=False)
