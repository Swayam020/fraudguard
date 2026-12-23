"""Entry point for the hosted demo: the API and the dashboard in one process.

The host runs a single Streamlit app, so this starts the FastAPI service in a
background thread and then runs the ordinary dashboard against it. The model
files come from the GitHub release and are checked against pinned hashes.

Run locally:
    streamlit run dashboard/live_demo.py
"""

from __future__ import annotations

import hashlib
import runpy
import sys
import threading
import time
from pathlib import Path

import httpx
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

RELEASE = "https://github.com/Swayam020/fraudguard/releases/download/model-files-v1"
MODEL_FILES = {
    "graph/hetero_data.pt": "d1da9e9b1c5394a8615e43c3b346733fa3740611e7d1daa2577402f377942c5b",
    "graph/hetero_gat_best.pt": "0c95f2f20113391bd62cc360ed8fb0fdd8cd16d13d639924055cfa0bb5e15532",
    "graph/account_id_map.parquet": (
        "01b7e748d05bca491766d3db1b2752a2dcca017a33a211a6c9ab506a9d62242e"
    ),
    "paysim_200k_features.parquet": (
        "78eb899723bdccf805c880e15807e6e5e7645db8547f83918aa1a3a459a89878"
    ),
}


def fetch_model_files() -> None:
    for relative, expected in MODEL_FILES.items():
        target = REPO_ROOT / "data" / "processed" / relative
        if target.exists():
            continue
        url = f"{RELEASE}/{target.name}"
        content = httpx.get(url, follow_redirects=True, timeout=120.0).raise_for_status().content
        if hashlib.sha256(content).hexdigest() != expected:
            raise RuntimeError(f"{target.name} does not match its pinned hash")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)


@st.cache_resource(show_spinner="Starting the scoring service. This takes a moment.")
def start_api() -> threading.Thread:
    """Start the API once per server process and wait until it answers."""
    fetch_model_files()

    import uvicorn

    server = uvicorn.Server(
        uvicorn.Config("fraudguard.serving.app:app", host="127.0.0.1", port=8000)
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(120):
        if server.started:
            return thread
        if not thread.is_alive():
            break
        time.sleep(0.5)
    raise RuntimeError("the scoring service did not start")


start_api()
runpy.run_path(str(Path(__file__).with_name("app.py")), run_name="__main__")
