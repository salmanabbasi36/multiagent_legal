from __future__ import annotations
import os
import asyncio
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from src.utils.config import load_config
from src.models.backbone import LLM
from src.rag.retriever import RAG
from src.rag.ingest import ingest_corpus
from src.agents.graph import build_graph

app = FastAPI(title="Legal Agents UI", version="0.1")
app.add_middleware(
  CORSMiddleware,
  allow_origins=["http://127.0.0.1", "http://localhost"],
  allow_credentials=True,
  allow_methods=["*"],
  allow_headers=["*"],
)

# Lazy-initialized singletons
_cfg: Optional[dict] = None
_llm: Optional[LLM] = None
_rag: Optional[RAG] = None
_init_lock = asyncio.Lock()


async def _ensure_ready(cfg_path: str = "configs/default.yaml"):
    global _cfg, _llm, _rag
    if _cfg is not None and _llm is not None and _rag is not None:
        return
    async with _init_lock:
        if _cfg is not None and _llm is not None and _rag is not None:
            return
        _cfg = load_config(cfg_path)
        # Auto-ingest if index missing but raw exists
        idx_dir = Path(_cfg["data"]["index_dir"])    
        raw_dir = Path(_cfg["data"]["raw_dir"])  
        if not idx_dir.exists():
            if list(raw_dir.rglob("*.txt")):
                ingest_corpus(
                    raw_dir=str(raw_dir),
                    index_dir=str(idx_dir),
                    chunk_size=_cfg["data"]["chunk_size"],
                    chunk_overlap=_cfg["data"]["chunk_overlap"],
                    embed_model=_cfg["retriever"]["embed_model"],
                )
            else:
                idx_dir.mkdir(parents=True, exist_ok=True)
        _llm = LLM(_cfg)
        _rag = RAG(_cfg["data"]["index_dir"], _cfg["retriever"]["embed_model"], _cfg["retriever"]["top_k"])


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
async def index():
    # Minimal single-file UI; no external assets required
    return """
<!doctype html>
<html lang=\"en\">
<head>
  <meta charset=\"utf-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
  <title>Legal Agents UI</title>
  <style>
    :root { --bg: #0b1020; --panel: #141a2a; --text: #e6eefc; --muted: #9fb0cf; --accent: #5aa5ff; }
    body { background: var(--bg); color: var(--text); font-family: system-ui, -apple-system, Segoe UI, Roboto, Ubuntu, sans-serif; margin:0; }
    .wrap { max-width: 920px; margin: 0 auto; padding: 24px; }
    h1 { font-size: 20px; margin: 0 0 16px; color: var(--text); }
    .card { background: var(--panel); border:1px solid #26324a; border-radius: 12px; padding:16px; }
    label { color: var(--muted); font-size: 13px; display:block; margin: 8px 0 4px; }
    input[type=text], textarea, select { width: 100%; background: #0e1424; color: var(--text); border:1px solid #2b3651; border-radius: 8px; padding: 10px 12px; font-size: 14px; }
    textarea { min-height: 100px; }
    .row { display: flex; gap: 12px; align-items: center; }
    .row > * { flex: 1; }
    .actions { margin-top: 12px; display:flex; gap: 12px; align-items: center; }
    button { background: var(--accent); color: #061026; border: none; border-radius: 8px; padding: 10px 14px; font-weight: 600; cursor: pointer; }
    button:disabled { opacity: 0.6; cursor: not-allowed; }
    .out { white-space: pre-wrap; background: #0e1424; border:1px solid #2b3651; border-radius: 8px; padding: 12px; min-height: 120px; }
    .hint { color: var(--muted); font-size: 12px; }
  </style>
</head>
<body>
  <div class=\"wrap\">
    <h1>Legal Agents UI</h1>
    <div class=\"card\">
      <div class=\"row\">
        <div>
          <label>Mode</label>
          <select id=\"mode\">
            <option value=\"statute_qa\">Statute QA</option>
            <option value=\"brief\">Brief</option>
          </select>
        </div>
        <div>
          <label>Fast mode</label>
          <select id=\"light\">
            <option value=\"true\" selected>On (attorney only)</option>
            <option value=\"false\">Off (full multi-agent)</option>
          </select>
        </div>
      </div>
      <label id=\"promptLabel\">Question</label>
      <textarea id=\"prompt\" placeholder=\"Ask a question about the statutes...\"></textarea>
      <div class=\"actions\">
        <button id=\"runBtn\">Run</button>
        <span id=\"status\" class=\"hint\"></span>
      </div>
    </div>

    <div style=\"height:12px\"></div>
    <div class=\"card\">
      <div class=\"row\">
        <div class=\"hint\">Attorney answer</div>
      </div>
      <div id=\"attorney\" class=\"out\"></div>
      <div id=\"judgeWrap\" style=\"display:none; margin-top:10px;\">
        <div class=\"hint\">Judge summary</div>
        <div id=\"judge\" class=\"out\"></div>
      </div>
    </div>
  </div>
  <script>
    const runBtn = document.getElementById('runBtn');
    const statusEl = document.getElementById('status');
    const modeEl = document.getElementById('mode');
    const lightEl = document.getElementById('light');
    const promptEl = document.getElementById('prompt');
    const promptLabel = document.getElementById('promptLabel');
    const attorneyEl = document.getElementById('attorney');
    const judgeWrap = document.getElementById('judgeWrap');
    const judgeEl = document.getElementById('judge');

    function syncLabels() {
      promptLabel.innerText = modeEl.value === 'brief' ? 'Facts' : 'Question';
      promptEl.placeholder = modeEl.value === 'brief' ? 'Provide facts to draft a brief...' : 'Ask a question about the statutes...';
    }
    syncLabels();
    modeEl.addEventListener('change', syncLabels);

    async function ask() {
      const prompt = promptEl.value.trim();
      const mode = modeEl.value;
      const light = lightEl.value === 'true';
      if (!prompt) { return; }
      runBtn.disabled = true; statusEl.textContent = 'Running...';
      attorneyEl.textContent = ''; judgeEl.textContent = ''; judgeWrap.style.display = 'none';
      try {
        const res = await fetch('/api/ask', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ prompt, mode, light })
        });
        const data = await res.json();
        if (data.error) throw new Error(data.error);
        attorneyEl.textContent = (data.attorney || '').trim();
        if (!light && data.judge) { judgeWrap.style.display = 'block'; judgeEl.textContent = (data.judge || '').trim(); }
      } catch (e) {
        attorneyEl.textContent = 'Error: ' + (e && e.message ? e.message : e);
      } finally {
        runBtn.disabled = false; statusEl.textContent = '';
      }
    }
    runBtn.addEventListener('click', ask);
    promptEl.addEventListener('keydown', (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') { ask(); }
    });
  </script>
</body>
</html>
    """


@app.post("/api/ask")
async def api_ask(payload: dict, request: Request):
    try:
        await _ensure_ready()
        mode = (payload.get("mode") or "statute_qa").strip().lower()
        prompt = (payload.get("prompt") or "").strip()
        light = bool(payload.get("light", True))
        if mode not in {"statute_qa", "brief"}:
            return JSONResponse({"error": "mode must be 'statute_qa' or 'brief'"}, status_code=400)
        if not prompt:
            return JSONResponse({"error": "prompt is required"}, status_code=400)
        graph = build_graph(_llm, _rag, _cfg, task=mode, light=light)
        out = graph.invoke({"query": prompt})
        return {
            "attorney": out.get("attorney", ""),
            "judge": out.get("judge", "") if not light else "",
        }
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


if __name__ == "__main__":
  import uvicorn
  host = os.getenv("HOST", "127.0.0.1")
  port = int(os.getenv("PORT", "8000"))
  uvicorn.run("src.web.server:app", host=host, port=port, reload=False)
