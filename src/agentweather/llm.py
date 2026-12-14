"""LLM client (Groq, OpenAI-compatible) with model fallback and full call logging.

Every attempt is written to agent_call_log; failed attempts also go to failure_log.
`chat` returns None when every model fails, so callers MUST have a deterministic fallback.
"""
import json
import os
import time
import requests
from . import config as C

URL = "https://api.groq.com/openai/v1/chat/completions"
_MAX = 6000


def chat(ctx, agent, system, user, json_mode=False, max_tokens=700):
    key = os.getenv("GROQ_API_KEY")
    prompt = f"[system] {system}\n[user] {user}"[:_MAX]
    if not key:
        _record(ctx, agent, "none", prompt, "", 0, "failed", "GROQ_API_KEY not set")
        return None
    for model in C.LLM_MODELS:
        t0 = time.time()
        body = {"model": model, "temperature": 0.3, "max_tokens": max_tokens + 600,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if model.startswith("openai/gpt-oss"):
            body["reasoning_effort"] = "low"
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        try:
            r = requests.post(URL, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=40)
            ms = int((time.time() - t0) * 1000)
            if r.status_code != 200:
                _record(ctx, agent, model, prompt, r.text[:300], ms, "failed", f"HTTP {r.status_code}")
                if r.status_code == 429:
                    time.sleep(3)
                continue
            text = r.json()["choices"][0]["message"]["content"]
            _record(ctx, agent, model, prompt, text, ms, "ok", "")
            return text
        except Exception as e:
            _record(ctx, agent, model, prompt, "", int((time.time() - t0) * 1000), "failed", type(e).__name__)
    return None


def parse_json(text):
    if not text:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return None


def _record(ctx, agent, model, prompt, response, ms, status, error):
    row = dict(run_id=ctx.run_id, agent=agent, model=model, prompt=prompt[:_MAX], response=response[:_MAX],
               latency_ms=int(ms), status=status, error=error)
    ctx.log.add("agent_call_log", **row)
    if status != "ok":
        ctx.log.add("failure_log", run_id=ctx.run_id, agent=agent, source="llm", model=model,
                    error=error, detail=response[:300])
