"""Start the local interview demo and open it once both services and the sample are ready."""

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import httpx

ROOT = Path(__file__).resolve().parents[1]
API = "http://127.0.0.1:8000"
UI = "http://127.0.0.1:8501"
SAMPLE = ROOT / "docs" / "field-guide.pdf"


def ready(url, check):
    try:
        with urlopen(url, timeout=2) as response:
            return check(response.read().decode())
    except (OSError, ValueError, URLError):
        return False


def start(name, port, url, check, args, env, logs):
    if ready(url, check):
        return
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(f"Port {port} is in use. Close the other service and reopen the demo.")
    print(f"Starting {name}...", flush=True)
    logfile = logs / f"{name}.log"
    with logfile.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", *args],
            cwd=ROOT,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            start_new_session=os.name != "nt",
        )
    for _ in range(420):
        if ready(url, check):
            return
        if process.poll() is not None:
            break
        time.sleep(1)
    raise RuntimeError(f"{name} did not become ready. See {logfile}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    logs = ROOT / ".venv" / "demo-logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(API_URL=API, PYTHONUTF8="1", OMP_NUM_THREADS="4", HF_HUB_DISABLE_TELEMETRY="1")
    cache = ROOT.parent / ".hf-cache"
    hub = cache / "hub"
    models = ["sentence-transformers--all-MiniLM-L6-v2", "cross-encoder--ms-marco-MiniLM-L-6-v2"]
    if all(any((hub / f"models--{m}" / "snapshots").glob("*/model.safetensors")) for m in models):
        env.update(HF_HOME=str(cache), HF_HUB_OFFLINE="1")
    start(
        "api",
        8000,
        API + "/openapi.json",
        lambda body: json.loads(body)["info"]["title"] == "RAG Document Q&A",
        ["uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000"],
        env,
        logs,
    )
    with httpx.Client(base_url=API, timeout=60) as client:
        content = SAMPLE.read_bytes()
        item = (
            client.post("/documents", files={"file": (SAMPLE.name, content, "application/pdf")})
            .raise_for_status()
            .json()
        )
        for _ in range(90):
            docs = client.get("/documents").raise_for_status().json()
            doc = next((d for d in docs if d["id"] == item["doc_id"]), {})
            if doc.get("status") == "done" and doc["chunk_count"]:
                break
            if doc.get("status") == "failed":
                raise RuntimeError(doc["error"])
            time.sleep(1)
        else:
            raise RuntimeError("The sample is still indexing. Reopen the launcher to check again.")
    start(
        "ui",
        8501,
        UI + "/_stcore/health",
        lambda body: body.strip() == "ok",
        [
            "streamlit",
            "run",
            "ui/streamlit_app.py",
            "--server.address=127.0.0.1",
            "--server.port=8501",
            "--server.headless=true",
            "--browser.gatherUsageStats=false",
        ],
        env,
        logs,
    )
    print(f"Knowledge Assistant is ready at {UI}", flush=True)
    if not args.no_browser:
        webbrowser.open(UI)


if __name__ == "__main__":
    main()
