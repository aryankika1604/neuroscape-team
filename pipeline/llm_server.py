"""Optional local server for the LLM Lab: serves the NeuroScape site and traces any
sentences you type through the model, live.

    uv run python llm_server.py            then open http://127.0.0.1:8000

The site itself is static and works without this (it then offers the pre-computed
example traces only). The server listens on localhost only.

  GET  /api/health   model name and size, so the page knows live tracing is available
  POST /api/trace      {"sentences": ["...", ...]} -> one binary trace (see llm_trace.pack)
  POST /api/intervene  {"sentence": "...", "layer": 4, "head": 10} -> a trace holding the sentence
                       twice: re-run with that attention head switched off, and untouched
"""
from __future__ import annotations

import argparse
import socket
import threading

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from common import ROOT
from llm_trace import DEFAULT_MODEL, MAX_SENTENCES, MAX_TOKENS, intervene, load_llm, trace

DEFAULT_PORT = 8000
MAX_SENTENCE_CHARACTERS = 400        # a longer sentence is cut (trace) or refused (intervene)
PORT_PROBE_SECONDS = 0.3             # how long to wait when testing a port
LOCALHOST_ADDRESSES = ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1"))
# The static site. Only the folders the page needs are exposed (not .git or the Python env).
STATIC_FOLDERS = ("src", "css", "data", "tools", "proposal")

app = FastAPI(title="NeuroScape LLM Lab", docs_url=None, redoc_url=None)
# The loaded model ("llm" stays None until it has been loaded) and the name of the model to load.
state = {"llm": None, "model_id": DEFAULT_MODEL}
lock = threading.Lock()          # one forward pass at a time

# The functions that answer a request have a comment and not a docstring, because FastAPI
# would publish a docstring in its description of the API (/openapi.json).


@app.middleware("http")
async def always_revalidate(request, call_next):
    """Tell the browser to check for newer files on every load. Without a caching rule a
    browser may keep old JavaScript for hours after the files changed, and the page then
    runs a mix of old and new code."""
    response = await call_next(request)
    response.headers.setdefault("Cache-Control", "no-cache")
    return response


def port_in_use(port: int) -> bool:
    """Is any server already answering on this port, on either localhost address?"""
    for family, host in LOCALHOST_ADDRESSES:
        try:
            with socket.socket(family, socket.SOCK_STREAM) as probe:
                probe.settimeout(PORT_PROBE_SECONDS)
                # connect_ex returns 0 when something accepted the connection
                if probe.connect_ex((host, port)) == 0:
                    return True
        except OSError:
            pass
    return False


# What the two POST requests must contain. FastAPI refuses a request that does not fit.
class TraceRequest(BaseModel):
    sentences: list[str] = Field(min_length=1, max_length=MAX_SENTENCES)


class InterveneRequest(BaseModel):
    sentence: str = Field(min_length=1, max_length=MAX_SENTENCE_CHARACTERS)
    layer: int = Field(ge=1)             # transformer layer, 1-based (the floor the head writes into)
    head: int = Field(ge=0)              # attention head, 0-based


def get_llm():
    """The loaded model. The first call loads it; the lock makes sure it is loaded only once."""
    with lock:
        if state["llm"] is None:
            state["llm"] = load_llm(state["model_id"])
        return state["llm"]


def trace_response(blob: bytes) -> Response:
    """Send a trace as raw bytes. "no-store": the browser must not keep a copy."""
    return Response(blob, media_type="application/octet-stream", headers={"Cache-Control": "no-store"})


@app.get("/api/health")
def health():
    # Answers immediately; the model is loaded in the background at start-up.
    return {"ok": True, "model": state["model_id"], "loaded": state["llm"] is not None,
            "maxSentences": MAX_SENTENCES, "maxTokens": MAX_TOKENS}


@app.post("/api/trace")
def make_trace(body: TraceRequest):
    # Run the typed sentences through the model and answer with one trace.
    sentences = []
    for sentence in body.sentences:
        if sentence.strip():
            sentences.append(sentence.strip()[:MAX_SENTENCE_CHARACTERS])
    if not sentences:
        raise HTTPException(422, "Type at least one sentence.")
    llm = get_llm()
    try:
        with lock:
            blob = trace(llm, sentences, title="Your text", note="Traced live on this machine.")
    except ValueError as err:
        # 422 = the request was understood but cannot be done; the page shows the message
        raise HTTPException(422, str(err)) from err
    return trace_response(blob)


@app.post("/api/intervene")
def make_intervention(body: InterveneRequest):
    # Run one sentence twice, with one attention head switched off and untouched.
    llm = get_llm()
    try:
        with lock:
            blob = intervene(llm, body.sentence, body.layer, body.head, title="One head removed")
    except ValueError as err:
        raise HTTPException(422, str(err)) from err
    return trace_response(blob)


# The static site: every folder in STATIC_FOLDERS is served as it is.
for folder in STATIC_FOLDERS:
    app.mount(f"/{folder}", StaticFiles(directory=ROOT / folder, html=True), name=folder)


@app.get("/")
@app.get("/index.html")
def index():
    # The page itself.
    return FileResponse(ROOT / "index.html")


@app.get("/ATTRIBUTION.md")
def attribution():
    # Sent as plain text so the browser shows it and does not download it.
    return FileResponse(ROOT / "ATTRIBUTION.md", media_type="text/plain; charset=utf-8")


def main():
    """Read the options, refuse to start if the port is taken, then start the server."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL, help="any Hugging Face causal LM that returns attention weights")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()
    state["model_id"] = args.model
    # A second server on the same port can sit on a different localhost address (for example
    # `python3 -m http.server`); the browser then reaches one or the other depending on the
    # address typed, which looks like a half-working app. Refuse to start instead.
    if port_in_use(args.port):
        raise SystemExit(f"Port {args.port} is already in use (another server is running). Stop it first, or pass --port.")
    threading.Thread(target=get_llm, daemon=True).start()      # warm up while the page loads
    print(f"NeuroScape with live LLM tracing: http://127.0.0.1:{args.port}  (model: {args.model})")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
