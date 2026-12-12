"""Launch script for the FastAPI + Responsive Web UI server."""

import sys
from pathlib import Path

import uvicorn

BACKEND_ROOT = Path(__file__).resolve().parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))


if __name__ == "__main__":
    uvicorn.run("app.api.server:app", host="127.0.0.1", port=8000, reload=False)
