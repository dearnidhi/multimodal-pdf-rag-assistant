"""
Backend API — Multimodal PDF Assistant  (FastAPI version)

Run (dev):    python app.py
              # serves on http://0.0.0.0:8000

Run (prod):   uvicorn app:app --host 0.0.0.0 --port 8000 --workers 1
              # IMPORTANT: use 1 worker — ENGINE state (the uploaded PDF's
              # chunks/embeddings/bm25 index) is kept in-process. Multiple
              # workers would not share the uploaded PDF.

Endpoints and request/response shapes are designed for the React frontend
(frontend/) under this project's root.

Embeddings, reranking, captioning, and answer generation all run against
cloud APIs (Cohere / Replicate / OpenRouter / Groq / Hugging Face / Anthropic)
— no local ML models are loaded.
"""

import os
import re
import io
import time
import random
import base64
import traceback
import pickle
import shutil
import concurrent.futures
import difflib
import tempfile
import threading
import uuid
from collections import Counter
from typing import List, Dict, Optional

import fitz  # PyMuPDF
import pdfplumber
import numpy as np
from PIL import Image, ImageOps, ImageFilter

# Local OCR (Tesseract) — recovers text/numbers baked into pictures (a scanned
# table, a chart exported as an image, a screenshotted spec sheet) that
# PyMuPDF/pdfplumber's table extraction can't see because there's no real text
# layer there, only pixels. Optional: the app still runs without it, just
# without that recovery.
try:
    import pytesseract
    _TESSERACT_CMD = os.environ.get("TESSERACT_CMD", "")
    if not _TESSERACT_CMD:
        for _cand in (r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                      r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"):
            if os.path.exists(_cand):
                _TESSERACT_CMD = _cand
                break
    if _TESSERACT_CMD:
        pytesseract.pytesseract.tesseract_cmd = _TESSERACT_CMD
    TESSERACT_AVAILABLE = True
except Exception as _e:
    pytesseract = None
    TESSERACT_AVAILABLE = False
    print(f"[OCR] pytesseract/Tesseract not available, OCR disabled: {_e}")

import requests
from dotenv import load_dotenv
import anthropic

from rank_bm25 import BM25Okapi

from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

import db  # SQLite Logging Module


# Lightweight no-op progress callable (replaces Streamlit progress).
class _NoopProgress:
    def __call__(self, *args, **kwargs):
        pass
    def __getattr__(self, _):
        return self.__call__


# =============================================================
# CONFIGURATION — CLOUD LLM  (scales from small manuals up to very large,
# multi-thousand-page technical documents)
# =============================================================
load_dotenv()

GROQ_API_KEY        = os.environ.get("GROQ_API_KEY", "")
OPENROUTER_API_KEY  = os.environ.get("OPENROUTER_API_KEY", "")
HF_TOKEN            = os.environ.get("HF_TOKEN", "")
HF_TOKEN_BACKUP     = os.environ.get("HF_TOKEN_BACKUP", "")
COHERE_API_KEY          = os.environ.get("COHERE_API_KEY", "")
COHERE_API_KEY_BACKUP   = os.environ.get("COHERE_API_KEY_BACKUP", "")
# Cohere's free trial tier caps each key at 1000 embed+rerank calls/month —
# easy to hit since both search (embed) and result-ranking (rerank) draw from
# the same pool. Extra free trial keys (each from its own Cohere signup) can
# be dropped in here as they're created, with no other code changes needed.
COHERE_API_KEY_BACKUP2  = os.environ.get("COHERE_API_KEY_BACKUP2", "")
COHERE_API_KEY_BACKUP3  = os.environ.get("COHERE_API_KEY_BACKUP3", "")
REPLICATE_API_TOKEN     = os.environ.get("REPLICATE_API_TOKEN", "")
ANTHROPIC_API_KEY       = os.environ.get("ANTHROPIC_API_KEY", "")

# Set ENABLE_PAID_PROVIDERS=true in .env to opt back into Claude (LLM answers)
# and Replicate (image-captioning fallback) — both are metered/billed. Default
# is off, so the whole app runs on genuinely free-tier providers only (Groq's
# free tier, OpenRouter's ":free" models, Cohere's free trial tier, local
# Tesseract OCR) and never incurs a charge.
ENABLE_PAID_PROVIDERS = os.environ.get("ENABLE_PAID_PROVIDERS", "").strip().lower() in ("1", "true", "yes")

CLAUDE_MODEL = "claude-opus-5"
anthropic_client = (
    anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    if ANTHROPIC_API_KEY and ENABLE_PAID_PROVIDERS else None
)

# Ordered fallback chain: (provider name, OpenAI-compatible base URL, api key,
# model id). Every entry here is a free-tier option — no billing required.
# Every model id below was verified live against the provider (2026-09) —
# both providers' catalogs and free-tier terms have shifted enough since
# older docs/training data that a guessed model id is likely to 404.
#   - Groq free developer tier, tried first: qwen3.8-27b answers directly at
#     low token budgets; the gpt-oss models are reasoning models that spend
#     some of max_tokens on hidden reasoning before visible output, so they
#     come after (fine for this app's normal max_tokens of 300-1200, just
#     less predictable at very small budgets).
#   - OpenRouter ":free" models next. NOTE: OpenRouter caps free-model usage
#     to a small daily quota unless the account has at least ~$10 balance
#     added (one-time, not spent) — see "free-models-per-day" in their 429
#     body. Requests are still $0 either way, just rate-limited harder
#     without that balance.
#   - HF's router as a last resort.
LLM_PROVIDERS = [
    ("Groq",                 "https://api.groq.com/openai/v1",   GROQ_API_KEY,       "qwen/qwen3.8-27b"),
    ("Groq-gptoss-120b",      "https://api.groq.com/openai/v1",   GROQ_API_KEY,       "openai/gpt-oss-120b"),
    ("Groq-gptoss-20b",       "https://api.groq.com/openai/v1",   GROQ_API_KEY,       "openai/gpt-oss-20b"),
    ("Groq-compound-mini",    "https://api.groq.com/openai/v1",   GROQ_API_KEY,       "groq/compound-mini"),
    # z-ai/glm-5.2:free was dropped — OpenRouter now returns 404 for it
    # ("no longer available for free"), so it was a dead fallback slot.
    ("OpenRouter-Gemma",      "https://openrouter.ai/api/v1",     OPENROUTER_API_KEY, "google/gemma-4-31b-it:free"),
    ("OpenRouter-Nemotron",   "https://openrouter.ai/api/v1",     OPENROUTER_API_KEY, "nvidia/nemotron-3-super-120b-a12b:free"),
    ("OpenRouter-NemotronUltra", "https://openrouter.ai/api/v1",  OPENROUTER_API_KEY, "nvidia/nemotron-3-ultra-550b-a55b:free"),
    ("OpenRouter-NexN2.5Pro", "https://openrouter.ai/api/v1",     OPENROUTER_API_KEY, "nex-agi/nex-n2.5-pro:free"),
    ("HF-router",             "https://router.huggingface.co/v1", HF_TOKEN,           "Qwen/Qwen2.5-72B-Instruct"),
    ("HF-router-backup",      "https://router.huggingface.co/v1", HF_TOKEN_BACKUP,    "Qwen/Qwen2.5-72B-Instruct"),
]

EMBED_MODEL = "embed-english-v3.0"
RERANK_MODEL = "rerank-english-v3.0"
COHERE_KEYS = [k for k in (COHERE_API_KEY, COHERE_API_KEY_BACKUP, COHERE_API_KEY_BACKUP2, COHERE_API_KEY_BACKUP3) if k]

REPLICATE_BLIP_VERSION = "2e1dddc8621f72155f24cf2e0adbde548458d3cab9f00c0139eea840d0ac4746"

MAX_IMAGES_TO_CAPTION = 220
# Captioning is network-bound (one round-trip per image to a vision model), not
# CPU-bound, so raising concurrency here is what actually shortens upload time
# for image-heavy PDFs — 2 workers meant ~50+ sequential round-trips for a
# 100-image document. 6 stays comfortably under the free-tier rate limits of
# the OpenRouter models in CAPTION_VISION_MODELS.
CAPTION_WORKERS = 6
EMBED_BATCH_SIZE = 96  # Cohere's per-request text limit for embed-english-v3.0
EMBED_WORKERS = 4  # concurrent embed requests. Higher (e.g. 8) indexes very large
# PDFs faster but bursts past a Cohere trial/standard key's per-minute rate limit
# more easily, triggering 429s (now retried with backoff in _cohere_call, but
# fewer concurrent requests means fewer retries needed in the first place).

CACHE_VERSION = "v24-ocr"  # bumped: image_meta chunks now include OCR'd text,
# so an old cache (built before OCR existed) must not be reused as-is.


def _cohere_call(endpoint, payload, timeout=60, max_retries=5):
    """POST to a Cohere v2 endpoint, trying the primary key then the backup key.

    Retries with exponential backoff on 429 (rate limit) and 5xx responses —
    Cohere enforces a per-minute request cap, and firing many concurrent embed
    batches (see EMBED_WORKERS) can legitimately trip that limit even on a
    healthy account. A short wait-and-retry clears it; without this, a single
    429 used to fail the entire upload.
    """
    last_err = None
    for key in COHERE_KEYS:
        delay = 2.0
        for attempt in range(max_retries):
            try:
                resp = requests.post(
                    f"https://api.cohere.com/v2/{endpoint}",
                    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                    json=payload,
                    timeout=timeout,
                )
                if resp.status_code == 429 or resp.status_code >= 500:
                    retry_after = resp.headers.get("Retry-After")
                    # Jitter spreads out the several concurrent EMBED_WORKERS threads
                    # that likely all just hit the same rate limit together, so they
                    # don't retry in lockstep and re-trigger it immediately.
                    wait = float(retry_after) if retry_after else delay + random.uniform(0, delay * 0.5)
                    print(f"[COHERE] {endpoint} got {resp.status_code}, retrying in "
                          f"{wait:.1f}s (attempt {attempt + 1}/{max_retries})")
                    time.sleep(wait)
                    delay = min(delay * 2, 30)
                    last_err = RuntimeError(f"{resp.status_code}: {resp.text[:200]}")
                    continue
                resp.raise_for_status()
                return resp.json()
            except requests.exceptions.RequestException as e:
                last_err = e
                time.sleep(delay + random.uniform(0, delay * 0.5))
                delay = min(delay * 2, 30)
                continue
        # Retries exhausted on this key — fall through to the backup key, if any.
    raise RuntimeError(f"Cohere {endpoint} failed on all keys. Last error: {last_err}")


def _embed_batch(batch, input_type):
    data = _cohere_call("embed", {
        "model": EMBED_MODEL,
        "texts": batch,
        "input_type": input_type,
        "embedding_types": ["float"],
    })
    return data["embeddings"]["float"]


def cohere_embed(texts, input_type="search_document"):
    """Embed a list of texts via Cohere, batched and sent concurrently (up to
    EMBED_WORKERS requests in flight), returning L2-normalized float32 vectors
    in the same order as `texts`. Concurrency is what makes indexing a very
    large document (tens of thousands of pages -> hundreds of thousands of
    chunks) finish in minutes instead of hours."""
    if isinstance(texts, str):
        texts = [texts]
    if not texts:
        return np.zeros((0, 1024), dtype="float32")

    batches = [texts[i:i + EMBED_BATCH_SIZE] for i in range(0, len(texts), EMBED_BATCH_SIZE)]
    results = [None] * len(batches)
    with concurrent.futures.ThreadPoolExecutor(max_workers=EMBED_WORKERS) as executor:
        future_to_idx = {executor.submit(_embed_batch, b, input_type): i for i, b in enumerate(batches)}
        for future in concurrent.futures.as_completed(future_to_idx):
            idx = future_to_idx[future]
            results[idx] = future.result()

    all_vecs = [vec for batch_vecs in results for vec in batch_vecs]
    arr = np.array(all_vecs, dtype="float32")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1e-9
    return arr / norms


def cohere_rerank(query, documents):
    """Rerank `documents` against `query` via Cohere, returning scores (0-1, higher=more
    relevant) in the SAME order as `documents` was passed in."""
    n = len(documents)
    scores = np.zeros(n, dtype="float32")
    if n == 0:
        return scores
    # Cohere caps documents per request; chunk defensively.
    CHUNK = 1000
    for i in range(0, n, CHUNK):
        batch = documents[i:i + CHUNK]
        data = _cohere_call("rerank", {
            "model": RERANK_MODEL,
            "query": query,
            "documents": batch,
            "top_n": len(batch),
        })
        for r in data["results"]:
            scores[i + r["index"]] = r["relevance_score"]
    return scores


# Free vision-capable chat models on OpenRouter, tried in order. Verified live:
# both correctly describe image content at zero cost (":free" tier). This is the
# primary captioning path; Replicate (paid, below) is the last-resort fallback.
CAPTION_VISION_MODELS = [
    ("OpenRouter-Gemma", "google/gemma-4-26b-a4b-it:free"),
    ("OpenRouter-MiniMax", "minimax/minimax-m3:free"),
]


def openrouter_vision_caption(pil_img: Image.Image, timeout=30) -> str:
    """Caption an image via a free OpenRouter vision chat model. Raises on
    total failure so the caller can fall back to Replicate."""
    rgb = pil_img.convert("RGB") if pil_img.mode != "RGB" else pil_img
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=85)
    data_uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    last_err = None
    for name, model in CAPTION_VISION_MODELS:
        if not OPENROUTER_API_KEY:
            break
        try:
            resp = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {OPENROUTER_API_KEY}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Describe this technical diagram or image in one concise sentence, focused on what it depicts."},
                            {"type": "image_url", "image_url": {"url": data_uri}},
                        ],
                    }],
                    "max_tokens": 60,
                },
                timeout=timeout,
            )
            resp.raise_for_status()
            text = resp.json()["choices"][0]["message"]["content"].strip()
            if text:
                return text
        except Exception as e:
            print(f"[CAPTION] {name} failed: {e}")
            last_err = e
            continue
    raise RuntimeError(f"All free vision caption models failed or are unconfigured. Last error: {last_err}")


def replicate_caption(pil_img: Image.Image) -> str:
    """Caption an image via Replicate-hosted BLIP. Returns '' on any failure so
    callers can fall back to a generic label."""
    try:
        buf = io.BytesIO()
        rgb = pil_img.convert("RGB") if pil_img.mode != "RGB" else pil_img
        rgb.save(buf, format="JPEG", quality=90)
        data_uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        resp = requests.post(
            "https://api.replicate.com/v1/predictions",
            headers={
                "Authorization": f"Bearer {REPLICATE_API_TOKEN}",
                "Content-Type": "application/json",
                "Prefer": "wait",
            },
            json={
                "version": REPLICATE_BLIP_VERSION,
                "input": {"image": data_uri, "task": "image_captioning"},
            },
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        output = data.get("output", "")
        if isinstance(output, str) and output.strip():
            return clean_text(output.replace("Caption:", ""))
        return ""
    except Exception as e:
        print("[REPLICATE CAPTION ERROR]", e)
        return ""


def _chat_completions_call(base_url, api_key, model, messages, max_tokens, temperature, timeout=60):
    resp = requests.post(
        f"{base_url}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 0.9,
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"].strip()
    if not content:
        # A 200 response with an empty completion happens occasionally (seen
        # from gpt-oss-120b via Groq) — treated as success before, which let
        # llm_generate() return a blank answer to the user instead of trying
        # the next provider. Raise so the fallback loop below moves on.
        raise RuntimeError(f"{model} returned an empty completion")
    # Some "reasoning" models (seen from a couple of the free fallback
    # models under a complex prompt, though not on a trivial one — so a
    # quick smoke test alone won't catch this) dump their internal
    # scratchpad straight into `content` instead of a real answer, e.g.
    # "We need to extract everything the document says about... The user
    # asks: ...". That's not a clean-vs-reasoning API field split, it's the
    # model narrating its own thought process as the whole response. Treat
    # it the same as an empty completion — reject and let the fallback loop
    # try the next provider — rather than showing the user a scratchpad.
    head = content[:200].lower()
    reasoning_leak_markers = (
        "<think>", "we need to", "let me think", "the user asks",
        "the user wants", "i need to extract", "i need to produce",
    )
    if any(m in head for m in reasoning_leak_markers):
        raise RuntimeError(f"{model} leaked reasoning/scratchpad text instead of a real answer")
    return content

def _claude_generate(messages, max_tokens, temperature, timeout=60):
    """Call Claude via the official Anthropic SDK. `messages` follows the
    OpenAI-style shape used throughout this file (system role inline), so
    system entries are pulled out into Claude's top-level `system` param.

    Claude Opus 5 has no sampling controls (temperature/top_p/top_k were
    removed from the API) — `temperature` is accepted here only to keep this
    function's signature interchangeable with `_chat_completions_call`, and
    is intentionally not forwarded. Lower `temperature` call sites (e.g.
    deterministic answers) still get Claude's default deterministic-leaning
    behavior; higher-temperature call sites (FAQ variety) get less variety on
    Claude than they did on temperature-tunable providers.
    """
    system_parts = [m["content"] for m in messages if m.get("role") == "system"]
    convo = [m for m in messages if m.get("role") != "system"]
    kwargs = {
        "model": CLAUDE_MODEL,
        "max_tokens": max_tokens,
        "messages": convo,
    }
    if system_parts:
        kwargs["system"] = "\n\n".join(system_parts)
    response = anthropic_client.with_options(timeout=timeout).messages.create(**kwargs)
    content = "".join(b.text for b in response.content if b.type == "text").strip()
    if not content:
        raise RuntimeError(f"{CLAUDE_MODEL} returned an empty completion")
    return content


def llm_generate(messages, max_tokens=700, temperature=0.0, prefer=None):
    """Cloud LLM call with automatic fallback across providers.

    By default (ENABLE_PAID_PROVIDERS unset/false) Claude is skipped entirely
    — anthropic_client is None — and this runs purely on the free-tier chain
    in LLM_PROVIDERS (Groq free tier -> OpenRouter ':free' models -> HF
    router). Set ENABLE_PAID_PROVIDERS=true in .env to try Claude first.
    Providers with no API key configured are skipped.

    `prefer`: optional provider name (matching the first field of a
    LLM_PROVIDERS entry) to move to the FRONT of the fallback order for this
    call only. Used for modes that must synthesize across many chunks at
    once (a full-document summary, or "everything the document says about
    X") — the default small/fast model is fine for a single-fact lookup,
    but noticeably under-synthesizes when it has to combine a dozen chunks
    into one coherent answer, so those modes reach for a bigger model
    first instead of only as a last-resort fallback.
    """
    last_err = None

    if anthropic_client is not None:
        try:
            return _claude_generate(messages, max_tokens, temperature)
        except Exception as e:
            print(f"[LLM] Claude ({CLAUDE_MODEL}) failed: {e}")
            last_err = e

    providers = LLM_PROVIDERS
    if prefer:
        preferred = [p for p in providers if p[0] == prefer]
        rest = [p for p in providers if p[0] != prefer]
        providers = preferred + rest

    for name, base_url, api_key, model in providers:
        if not api_key:
            continue
        try:
            return _chat_completions_call(base_url, api_key, model, messages, max_tokens, temperature)
        except Exception as e:
            print(f"[LLM] {name} ({model}) failed: {e}")
            last_err = e
            continue
    raise RuntimeError(f"All LLM providers failed or are unconfigured. Last error: {last_err}")


def rewrite_query_for_search(raw_query: str):
    """Normalize a possibly informal / typo-laden / compound question into
    1-4 clean, focused search queries — one per distinct thing being asked.

    A question like "if i am indian applicant, what are the forms should i
    submit, what is the percentage of amount does an indin applicant should
    apply" bundles two different lookups (forms to submit; percentage
    amount) into one long, informally-phrased sentence. Searching with that
    whole sentence as one query dilutes both signals — hybrid_retrieve() is
    called once per line returned here instead, and the results are merged,
    so each sub-question gets its own dedicated retrieval pass.

    That same example also exposed a second, separate problem: a formal
    administrative/legal document almost never names individual countries —
    it categorizes by broad status instead ("U.S. entity" vs "non-U.S. /
    international entity"). Searching for "Indian applicant" literally finds
    nothing, even though the document's "non-U.S. entity" rules are exactly
    the answer. An extra rewrite using that likely general category is added
    for this case specifically, alongside (not instead of) the literal one,
    since the literal term is still worth searching for on the chance the
    document does name it directly.

    Falls back to the original raw query untouched on any failure (timeout,
    all providers down, empty response) — this must never block the chat
    from answering, it's a retrieval-quality booster, not a requirement.
    """
    try:
        prompt = (
            "Rewrite the user's question below into 1 to 3 clean, well-formed search "
            "queries for searching a document — one query per DISTINCT thing being asked. "
            "Fix obvious spelling mistakes.\n\n"
            "SPECIAL CASE: if the question names a specific country or nationality (e.g. "
            "'Indian applicant', 'a German company'), ADD ONE MORE query using the general "
            "administrative/legal category a formal document would likely use instead of "
            "naming that country (e.g. 'non-U.S. entity requirements', 'international "
            "entity forms') — formal documents almost always categorize by broad status "
            "like this rather than naming individual countries, so this second phrasing is "
            "often the one that actually matches the text. Keep the literal country-named "
            "query too, in case the document does name it directly.\n\n"
            "If it's really just one simple question with no such case, output just one "
            "line. Do NOT answer the question and do NOT add any information that isn't "
            "implied by the original question — only rewrite it for searching.\n\n"
            f"Question: {raw_query}\n\n"
            "Output ONLY the rewritten query/queries, one per line, nothing else:"
        )
        raw = llm_generate([{"role": "user", "content": prompt}], max_tokens=160, temperature=0.0)
        lines = [l.strip(" -*\t") for l in raw.splitlines() if l.strip()]
        lines = [l for l in lines if 3 <= len(l) <= 300]
        return lines[:4] if lines else [raw_query]
    except Exception as e:
        print(f"[QUERY REWRITE] failed, using original query: {e}")
        return [raw_query]

# =============================================================
# DYNAMIC FAQ GENERATION
# =============================================================
def _parse_faq_questions(raw: str) -> list:
    questions = []
    question_starters = (
        "what", "how", "where", "why", "when", "who", "which",
        "does", "do", "is", "are", "can", "should", "would",
        "will", "explain", "describe", "list", "define", "name"
    )
    for line in raw.split("\n"):
        line = line.strip()
        if not line:
            continue
        line = re.sub(r"^\*+\s*", "", line)
        line = re.sub(r"^Q\s*\d+[:.\)\-]\s*", "", line, flags=re.I)
        line = re.sub(r"^Question\s*\d+[:.\)\-]\s*", "", line, flags=re.I)
        line = re.sub(r"^\d+[\.\)]\s*", "", line)
        line = re.sub(r"^[-•·]\s*", "", line)
        line = line.strip("* ").strip()
        if not line:
            continue
        if len(line) < 8 or len(line) > 280:
            continue
        if line.endswith("?"):
            questions.append(line)
        else:
            first_word = line.split()[0].lower().strip(".,;:")
            if first_word in question_starters:
                line = line.rstrip(".!,;:") + "?"
                questions.append(line)
        if len(questions) == 5:
            break
    return questions


def generate_pdf_faq_questions(chunks):
    try:
        if not chunks:
            return []
        text_parts = []
        for c in chunks:
            if isinstance(c, dict):
                t = c.get("text", "")
                # Skip very short/trivial chunks (page headers, stray labels)
                # that don't have enough content to ground a real question.
                if isinstance(t, str) and len(t.strip()) > 80:
                    text_parts.append(t.strip())
        if not text_parts:
            return []
        n = min(5, len(text_parts))
        step = max(1, len(text_parts) // n)
        sample = text_parts[::step][:n]

        # Excerpts are numbered and kept clearly separated, and the model is
        # told never to combine facts across them — a blended-context prompt
        # previously let the LLM mix an unrelated fact/number from one part of
        # the document with a device name from another part into a single
        # question that isn't actually answerable (e.g. pairing a motor
        # drive's current rating with "the electromagnetic flowmeter").
        excerpt_block = "\n\n".join(
            f"--- EXCERPT {i + 1} ---\n{s[:900]}" for i, s in enumerate(sample)
        )

        prompt = (
            "You are an expert at writing FAQ questions for a technical PDF document.\n"
            f"Below are {len(sample)} separate excerpts from DIFFERENT parts of the document, each numbered.\n"
            "Write ONE standalone question PER EXCERPT, using ONLY facts, numbers, and device/equipment "
            "names that appear INSIDE THAT SAME EXCERPT.\n\n"
            "STRICT RULES:\n"
            "- NEVER combine a fact, number, or device/equipment name from one excerpt with a fact from "
            "a different excerpt in the same question.\n"
            "- Do NOT write a 'why' / 'what is the reason' / 'what causes' question unless the excerpt "
            "ITSELF gives a reason or explanation — if it only states a rule, requirement, or fact with "
            "no justification (e.g. 'X shall be totally banned', with no 'because...'), ask a 'what' "
            "question about the rule itself instead of inventing a 'why' the excerpt can't answer.\n"
            "- If an excerpt has nothing question-worthy (e.g. a table of contents or index), skip it "
            "and simply write no question for it.\n"
            "- Output ONLY the questions, one per line, NO answers, NO explanations, NO numbering, "
            "NO bullet points, NO excerpt labels.\n"
            "- Each question must end with a question mark (?).\n\n"
            f"{excerpt_block}\n\n"
            f"Now write up to {len(sample)} questions, one per line, each ending with ?:"
        )

        all_questions = []
        for attempt in range(3):
            temp = 0.4 + attempt * 0.15
            raw = llm_generate(
                [{"role": "user", "content": prompt}],
                max_tokens=500,
                temperature=temp,
            )
            parsed = _parse_faq_questions(raw)
            for q in parsed:
                if q.lower() not in {x.lower() for x in all_questions}:
                    all_questions.append(q)
                if len(all_questions) == 5:
                    break
            print(f"[FAQ] attempt {attempt+1}: got {len(parsed)} parsed, total unique = {len(all_questions)}")
            if len(all_questions) >= 5:
                break

        return all_questions[:5]
    except Exception as e:
        print(f"[FAQ generation error] {e}")
        return []

# =============================================================
# UTILS
# =============================================================
def clean_text(text: str) -> str:
    text = re.sub(r"\n+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def table_to_markdown(table: list) -> str:
    if not table or len(table) < 1:
        return ""
    cleaned = [[str(c).replace("\n", " ").strip() if c else "" for c in row] for row in table]
    if all(all(c == "" for c in r) for r in cleaned):
        return ""
    header = cleaned[0]
    ncols = len(header)
    md = "| " + " | ".join(header) + " |\n"
    md += "| " + " | ".join(["---"] * ncols) + " |\n"
    for row in cleaned[1:]:
        while len(row) < ncols:
            row.append("")
        md += "| " + " | ".join(row[:ncols]) + " |\n"
    return md.strip()


def pil_to_base64(img: Image.Image, max_px: int = 1200) -> str:
    buf = io.BytesIO()
    has_alpha = (img.mode in ("RGBA", "LA")) or (img.mode == "P" and "transparency" in img.info)

    if has_alpha:
        if img.mode != "RGBA":
            img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        out = bg
        fmt_ext = "png"
        out.thumbnail((max_px, max_px), Image.LANCZOS)
        out.save(buf, format="PNG", optimize=True)
    else:
        out = img if img.mode == "RGB" else img.convert("RGB")
        fmt_ext = "jpeg"
        out.thumbnail((max_px, max_px), Image.LANCZOS)
        out.save(buf, format="JPEG", quality=92, optimize=True)

    return f"{fmt_ext}|{base64.b64encode(buf.getvalue()).decode()}"

def caption_image_fast(pil_img: Image.Image) -> str:
    try:
        return clean_text(openrouter_vision_caption(pil_img))
    except Exception as e:
        if not ENABLE_PAID_PROVIDERS:
            # Replicate is billed per prediction — skipped by default so
            # captioning never costs anything; a generic label is used
            # instead (OCR still recovers any real text in the image).
            print(f"[CAPTION] Free vision models failed, no paid fallback (ENABLE_PAID_PROVIDERS=false): {e}")
            return "technical diagram or figure"
        print("[CAPTION] Free vision models failed, trying Replicate:", e)
        caption = replicate_caption(pil_img)
        return caption if caption else "technical diagram or figure"

def ocr_image_text(pil_img: Image.Image, min_len: int = 8, min_confidence: int = 40) -> str:
    """Run local Tesseract OCR on an image crop to recover text/numbers that
    are baked into the picture itself — e.g. a scanned or screenshotted table
    or chart, which has no real text layer in the PDF, so PyMuPDF/pdfplumber's
    table extraction never sees it. Returns '' if OCR is unavailable, errors,
    or finds nothing usable (so callers can just skip it)."""
    if not TESSERACT_AVAILABLE:
        return ""
    try:
        rgb = pil_img.convert("RGB") if pil_img.mode != "RGB" else pil_img
        # Tesseract's accuracy drops sharply on small crops — upscale so the
        # longer side is at least ~900px before running it.
        if max(rgb.size) < 900:
            scale = 900 / max(rgb.size)
            rgb = rgb.resize((max(1, int(rgb.width * scale)), max(1, int(rgb.height * scale))), Image.LANCZOS)

        # Grayscale + auto-contrast + a mild sharpen measurably improves
        # Tesseract's accuracy on scanned/photographed pages, which tend to
        # be low-contrast or slightly blurry compared to a clean digital
        # screenshot — this is the single biggest lever for scanned-PDF OCR
        # quality, and it's all local/offline (no extra dependency or cost).
        gray = ImageOps.grayscale(rgb)
        gray = ImageOps.autocontrast(gray, cutoff=1)
        gray = gray.filter(ImageFilter.SHARPEN)

        # image_to_data (instead of image_to_string) exposes a per-word
        # confidence score, so low-confidence noise — Tesseract's guesses on
        # blurry, rotated, or non-text regions — can be dropped instead of
        # polluting the chunk text that retrieval and the LLM both rely on.
        data = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT)
        words = [
            w.strip()
            for w, conf in zip(data.get("text", []), data.get("conf", []))
            if w.strip() and _ocr_conf(conf) >= min_confidence
        ]
        text = clean_text(" ".join(words))
        return text if len(text) >= min_len else ""
    except Exception as e:
        print(f"[OCR] failed: {e}")
        return ""

def _ocr_conf(raw) -> float:
    # Tesseract reports -1 for boxes it didn't classify as text at all;
    # treat anything unparsable the same way rather than letting it crash.
    try:
        return float(raw)
    except (TypeError, ValueError):
        return -1.0

def merge_rects(rects, gap: float = 35):
    if not rects:
        return []
    rects = [fitz.Rect(r) for r in rects]
    merged = []
    for r in rects:
        added = False
        expanded_r = r + (-gap, -gap, gap, gap)
        for i, m in enumerate(merged):
            expanded_m = m + (-gap, -gap, gap, gap)
            if expanded_r.intersects(expanded_m):
                merged[i] = m | r
                added = True
                break
        if not added:
            merged.append(r)
    changed = True
    while changed:
        changed = False
        new_merged = []
        for r in merged:
            added = False
            expanded_r = r + (-gap, -gap, gap, gap)
            for i, m in enumerate(new_merged):
                expanded_m = m + (-gap, -gap, gap, gap)
                if expanded_r.intersects(expanded_m):
                    new_merged[i] = m | r
                    added = True
                    changed = True
                    break
            if not added:
                new_merged.append(r)
        merged = new_merged
    return merged

def extract_vector_visuals_from_page(page, page_no: int, concept_fn, strip_fn=lambda t: t):
    vector_items = []
    try:
        drawings = page.get_drawings()
    except Exception:
        return vector_items
    rects = []
    for d in drawings:
        rect = d.get("rect")
        if not rect:
            continue
        rect = fitz.Rect(rect)
        if rect.width < 40 or rect.height < 30:
            continue
        page_area = page.rect.width * page.rect.height
        rect_area = rect.width * rect.height
        if rect_area > page_area * 0.65:
            continue
        rects.append(rect)
    merged_rects = merge_rects(rects, gap=45)
    for rect in merged_rects:
        try:
            crop_rect = rect + (-25, -25, 25, 25)
            crop_rect = crop_rect & page.rect
            if crop_rect.width < 80 or crop_rect.height < 60:
                continue
            page_area = page.rect.width * page.rect.height
            crop_area = crop_rect.width * crop_rect.height
            if crop_area > page_area * 0.55:
                continue
            pix = page.get_pixmap(clip=crop_rect, dpi=200, alpha=False, colorspace=fitz.csRGB)
            pil_img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
            if pil_img.width < 80 or pil_img.height < 60:
                continue
            if np.array(pil_img).std() < 3:
                continue
            surrounding_text = strip_fn(page.get_text("text", clip=crop_rect).strip())
            vector_items.append({
                "page": page_no,
                "base64": pil_to_base64(pil_img),
                "caption": f"Vector visual / callout / diagram: {surrounding_text[:300]}",
                "concept": concept_fn(rect.y0),
                "image": pil_img,
            })
        except Exception:
            continue
    return vector_items

# =============================================================
# EXTRACTION  (memory-friendly — processes one page at a time, so memory use
# stays flat regardless of total page count)
# =============================================================
def extract_pdf_comprehensive(path: str, progress=_NoopProgress()):
    all_chunks: List[Dict] = []
    images: List[Dict] = []
    progress(0.05, desc="Opening PDF...")
    doc = fitz.open(path)
    current_concept = "Intro/Overview"
    # A figure is sometimes pushed to the top of the NEXT page by ordinary
    # PDF layout/pagination even though the text that introduces it, and the
    # heading it actually belongs to, are on the PREVIOUS page — e.g.
    # "...as in Figure 8.13 (overleaf)" under "8.6.3 One-way See-through
    # Public Toilets", with a different heading ("8.7 Community Toilets")
    # already introduced right before the page break. Tracked here so that
    # when a heading turns out to have been the last thing near the BOTTOM
    # of its page, the page after it can fall back to the PRIOR heading for
    # any image/text appearing before that page's own first heading.
    concept_before_current = current_concept
    last_heading_near_bottom = False
    # The document's own identity (its title, or — for a resume — the
    # person's name) usually only appears once, at the very top. Once a
    # chunk is split away from that, a reranker sees it in total isolation:
    # "Senior AI/ML Engineer - Some Company, dates" could be about anyone,
    # so a query naming the person scores it as barely relevant even though
    # it's plainly the right chunk to a human reader who has the whole
    # document's context. Captured once, from the very first heading found,
    # and prepended to every chunk's own text below so each chunk carries
    # that identity into embedding/reranking, not just as a display label
    # attached after retrieval has already happened.
    document_title = None
    total_pages = len(doc)

    # Running headers/footers (e.g. "CHAPTER 8: DECENTRALIZED SEWERAGE SYSTEM
    # / Part A: Engineering / 8 - 9") repeat on nearly every page, only the
    # page number differing. The image-caption text below is grabbed from a
    # box around each image, and when an image sits near the top of a page
    # that box catches this boilerplate too — cluttering every caption with
    # the same junk and, once the UI truncates a caption for display, often
    # hiding the real caption entirely behind it. Detect these repeated lines
    # up front (normalizing away digits so "8 - 9" / "8 - 10" count as the
    # same line) and strip them out of every caption. This pre-pass only
    # reads two thin strips (page header/footer bands) per page, so it adds
    # negligible time next to the full per-page processing below.
    _norm_re = re.compile(r"\d+")
    _line_counts = Counter()
    for _pn in range(total_pages):
        _pg = doc[_pn]
        _band_text = (
            _pg.get_text("text", clip=fitz.Rect(0, 0, _pg.rect.width, 70))
            + "\n"
            + _pg.get_text("text", clip=fitz.Rect(0, _pg.rect.height - 40, _pg.rect.width, _pg.rect.height))
        )
        for _line in _band_text.splitlines():
            _line = _line.strip()
            if len(_line) >= 4:
                _line_counts[_norm_re.sub("#", _line)] += 1
    _boilerplate_min_hits = max(3, int(total_pages * 0.25))
    boilerplate_lines = {ln for ln, cnt in _line_counts.items() if cnt >= _boilerplate_min_hits}

    def strip_boilerplate(text: str) -> str:
        if not boilerplate_lines or not text:
            return text
        kept = [
            line for line in text.splitlines()
            if _norm_re.sub("#", line.strip()) not in boilerplate_lines
        ]
        return "\n".join(kept).strip()

    MAX_RASTER_IMAGES_PER_PAGE = 8
    MAX_VECTOR_VISUALS_PER_PAGE = 4
    HARD_IMAGE_CAP = 800

    # Pages where PyMuPDF's find_tables() already found at least one table —
    # the pdfplumber fallback pass below skips these, since re-parsing a page
    # pdfplumber (a much slower engine) has already been covered for is pure
    # wasted time, not extra coverage.
    fitz_table_pages = set()

    for pn in range(total_pages):
        if pn % 5 == 0 or pn == total_pages - 1:
            progress(0.05 + (pn + 1) / total_pages * 0.65,
                     desc=f"Processing Page {pn+1}/{total_pages}...")
        page = doc[pn]

        try:
            tabs = page.find_tables()
            for tab in tabs:
                md = table_to_markdown(tab.extract())
                if len(md) > 20:
                    all_chunks.append({
                        "page": pn + 1, "text": f"### [TABLE DATA]\n{md}",
                        "type": "table", "concept": current_concept,
                    })
                    fitz_table_pages.add(pn + 1)
        except Exception:
            pass

        try:
            blocks = page.get_text("dict", flags=11)["blocks"]
        except Exception:
            blocks = []

        # Previously the whole page's text was concatenated into one blob
        # BEFORE chunking, so heading-position information was lost — every
        # chunk from a page ended up labeled with whatever heading happened
        # to be the LAST one seen on that page, even chunks that actually
        # covered an earlier, different subsection's text. Two adjacent
        # subsections (e.g. "8.2.2 Idle Volumes..." and "8.2.3 Idle
        # Investment...") could land in the very same chunk, both mislabeled
        # under the second heading — so a question about either one pulled
        # the same blended chunk and got a near-duplicate answer, with the
        # wrong figure attached. Segmenting the page at each heading BEFORE
        # word-windowing keeps each subsection's text (and label) separate.
        # A numbered subsection heading ("8.2.3 Idle Investment...") is
        # detected even when it isn't bold/oversized, since not every
        # subsection heading in this kind of document actually renders that
        # way — the bold/size heuristic alone was missing some of them.
        _section_num_re = re.compile(r"^\d{1,2}(?:\.\d{1,2}){1,3}\s+[A-Z]")
        page_segments = []
        seg_parts = []
        # A heading that appears near the BOTTOM of a page — e.g. "8.7
        # Community Toilets" as the last line before a page break — was
        # wrongly inherited by an image sitting at the TOP of the NEXT page,
        # even when that image (like Figure 8.13, a public-toilet example
        # under 8.6.3) actually belongs to the section that ended on the
        # previous page. Recording each heading's own vertical position lets
        # images/tables below look up the heading that was actually above
        # them on the page, instead of blindly taking whatever concept the
        # page's text processing happened to end on.
        concept_at_page_start = concept_before_current if last_heading_near_bottom else current_concept
        heading_checkpoints = []
        for b in blocks:
            if b.get("type") == 0:
                for line in b.get("lines", []):
                    for span in line.get("spans", []):
                        txt = clean_text(span.get("text", ""))
                        if not txt:
                            continue
                        is_heading = (
                            ("bold" in span.get("font", "").lower() or span.get("size", 0) > 12)
                            or _section_num_re.match(txt)
                        ) and len(txt) < 100
                        if is_heading:
                            if seg_parts:
                                page_segments.append((current_concept, " ".join(seg_parts).strip()))
                                seg_parts = []
                            concept_before_current = current_concept
                            current_concept = txt
                            if document_title is None:
                                document_title = txt
                            bbox = span.get("bbox")
                            if bbox:
                                heading_checkpoints.append((bbox[1], txt))
                                last_heading_near_bottom = bbox[1] > page.rect.height * 0.8
                            else:
                                last_heading_near_bottom = False
                        seg_parts.append(txt)
        if seg_parts:
            page_segments.append((current_concept, " ".join(seg_parts).strip()))
        heading_checkpoints.sort(key=lambda hc: hc[0])

        def concept_for_y(y):
            result = concept_at_page_start
            for cy, ctext in heading_checkpoints:
                if cy <= y:
                    result = ctext
                else:
                    break
            return result

        for seg_concept, seg_text in page_segments:
            if len(seg_text) <= 15:
                continue
            words = seg_text.split()
            for i in range(0, len(words), 350):
                chunk_words = words[i: i + 450]
                # The 10-word floor made sense against a whole page's worth
                # of leftover words, but a single subsection segment is
                # often naturally short — a strict floor here would silently
                # drop entire short subsections instead of just a
                # negligible tail.
                if len(chunk_words) < 3:
                    continue
                chunk_text = " ".join(chunk_words)
                # Prepend the document's own identity so this chunk isn't
                # judged by embedding/reranking in total isolation — see the
                # document_title comment above. Skipped when the chunk
                # already opens with it (the chunk the title itself came
                # from), so it isn't duplicated there.
                if document_title and document_title.lower() not in chunk_text[:200].lower():
                    chunk_text = f"[{document_title}] {chunk_text}"
                all_chunks.append({
                    "page": pn + 1, "text": chunk_text,
                    "type": "text", "concept": seg_concept,
                })

        page_img_count = 0
        try:
            for img_info in page.get_images(full=True):
                if page_img_count >= MAX_RASTER_IMAGES_PER_PAGE:
                    break
                if len(images) >= HARD_IMAGE_CAP:
                    break
                xref = img_info[0]
                smask = img_info[1]
                try:
                    pix = fitz.Pixmap(doc, xref)
                    if pix.colorspace is None or pix.colorspace.n not in (3,):
                        pix = fitz.Pixmap(fitz.csRGB, pix)
                    if smask:
                        try:
                            mask_pix = fitz.Pixmap(doc, smask)
                            pix = fitz.Pixmap(pix, mask_pix)
                        except Exception:
                            pass
                    png_bytes = pix.tobytes("png")
                    pil_img = Image.open(io.BytesIO(png_bytes))
                    if pil_img.mode not in ("RGB", "RGBA"):
                        pil_img = pil_img.convert("RGBA" if "A" in pil_img.mode else "RGB")
                except Exception as e:
                    print(f"[IMG decode skip xref={xref}] {e}")
                    continue

                if pil_img.width < 50 or pil_img.height < 50:
                    continue
                check_img = pil_img.convert("RGB") if pil_img.mode != "RGB" else pil_img
                if np.array(check_img).std() < 2:
                    continue

                rects = page.get_image_rects(xref)
                surrounding_text = ""
                if rects:
                    # The 200pt window below the image used to reach several
                    # paragraphs past the actual figure caption on a dense
                    # page — e.g. capturing "...laid at shallow depths..."
                    # from unrelated body text well below Figure 8.4's real
                    # caption. That stray word then made Figure 8.4 rerank as
                    # a near-perfect match for an unrelated "Shallow Sewers"
                    # question. Narrowed to catch just the caption (plus a
                    # short description, if any), not the following prose;
                    # the char cap below is a second safety net for the same
                    # problem on a page with unusually tight line spacing.
                    search_rect = rects[0] + (-50, -20, 50, 90)
                    surrounding_text = strip_boilerplate(page.get_text("text", clip=search_rect).strip())

                images.append({
                    "page": pn + 1,
                    "base64": pil_to_base64(pil_img),
                    "caption": f"Diagram: {surrounding_text[:300]}",
                    "concept": concept_for_y(rects[0].y0) if rects else current_concept,
                    "image": pil_img,
                })
                page_img_count += 1
        except Exception:
            pass

        try:
            if len(images) < HARD_IMAGE_CAP:
                vector_visuals = extract_vector_visuals_from_page(
                    page=page, page_no=pn + 1, concept_fn=concept_for_y, strip_fn=strip_boilerplate
                )
                vv_count = 0
                for vv in vector_visuals:
                    if vv_count >= MAX_VECTOR_VISUALS_PER_PAGE:
                        break
                    if len(images) >= HARD_IMAGE_CAP:
                        break
                    duplicate = False
                    for im in images:
                        if im.get("page") == vv.get("page") and im.get("caption") == vv.get("caption"):
                            duplicate = True
                            break
                    if not duplicate:
                        images.append(vv)
                        vv_count += 1
        except Exception:
            pass

    progress(0.78, desc="Finalizing tables...")
    try:
        with pdfplumber.open(path) as pdf:
            for idx, p in enumerate(pdf.pages):
                if (idx + 1) in fitz_table_pages:
                    continue  # already got a table here via the faster PyMuPDF pass
                for tbl in p.extract_tables() or []:
                    md = table_to_markdown(tbl)
                    if len(md) > 30 and not any(md[:50] in c["text"] for c in all_chunks if c["type"] == "table"):
                        all_chunks.append({
                            "page": idx + 1, "text": f"### [TABLE DATA]\n{md}",
                            "type": "table", "concept": "Appendix",
                        })
    except Exception:
        pass

    def process_image(img_info):
        try:
            cap = caption_image_fast(img_info["image"])
            if cap:
                img_info['caption'] = f"{img_info['caption']} | AI View: {cap}"
        except Exception:
            pass
        # OCR runs alongside captioning in the same worker pool — it's a
        # subprocess call (Tesseract), so it doesn't block other threads. This
        # is what recovers actual numbers/labels from an image-based table or
        # chart, which the caption alone (a one-sentence description) can't.
        try:
            ocr_text = ocr_image_text(img_info["image"])
            if ocr_text:
                img_info['ocr_text'] = ocr_text
        except Exception:
            pass
        return img_info

    if images:
        progress(0.88, desc=f"Captioning up to {MAX_IMAGES_TO_CAPTION} diagrams...")
        images_to_caption = images[:MAX_IMAGES_TO_CAPTION]
        images_not_captioned = images[MAX_IMAGES_TO_CAPTION:]
        with concurrent.futures.ThreadPoolExecutor(max_workers=CAPTION_WORKERS) as executor:
            images_to_caption = list(executor.map(process_image, images_to_caption))
        images = images_to_caption + images_not_captioned
        for im in images:
            chunk_text = f"### [TECHNICAL DIAGRAM]\n{im['caption']}"
            ocr_text = im.get('ocr_text')
            if ocr_text:
                # Indexed as its own labeled section so retrieval/rerank can
                # match on the actual numbers/words the image contains, not
                # just the AI-generated description of it.
                chunk_text += f"\n\n### [TEXT DETECTED IN IMAGE VIA OCR]\n{ocr_text}"
            all_chunks.append({
                "page": im['page'], "text": chunk_text,
                "type": "image_meta", "concept": im['concept'],
            })
            im.pop('image', None)
            # Stable short id so this image can be served from /image/<id>
            # instead of being embedded inline as a 10,000+ character base64
            # string — long inline data: URIs were silently breaking in the
            # frontend's Markdown/HTML parsing pipeline (empty src attribute).
            im['id'] = uuid.uuid4().hex[:16]

    doc.close()
    progress(1.0, desc="Extraction Complete ✓")
    return all_chunks, images

# =============================================================
# HYBRID RETRIEVAL
# =============================================================
def hybrid_retrieve(query: str, chunks: List[Dict], embs: np.ndarray, bm25: BM25Okapi, top_k: int = 20):
    if not chunks or embs is None:
        return []
    q_emb = cohere_embed([query], input_type="search_query")
    vs = np.dot(embs, q_emb.T).squeeze()
    if vs.ndim == 0:
        vs = np.array([float(vs)])
    stop_words = {"what", "is", "the", "a", "an", "of", "and", "in", "to", "for", "with", "on", "by", "at"}
    query_tokens = [w for w in query.lower().split() if w not in stop_words]
    bs = np.array(bm25.get_scores(query_tokens), dtype="float32")

    def normalize(x):
        return (x - x.min()) / (x.max() - x.min() + 1e-9) if x.max() > x.min() else np.zeros_like(x)

    scores = 0.6 * normalize(vs) + 0.4 * normalize(bs)
    top_indices = np.argsort(scores)[::-1][:top_k]
    candidate_chunks = [chunks[int(i)] for i in top_indices]
    documents = [c["text"][:600] for c in candidate_chunks]
    rerank_scores = cohere_rerank(query, documents)
    final_indices = np.argsort(rerank_scores)[::-1]
    sorted_chunks = [candidate_chunks[int(i)] for i in final_indices]
    sorted_scores = [float(rerank_scores[int(i)]) for i in final_indices]
    results = []
    result_scores = []
    for i, chunk in enumerate(sorted_chunks):
        # Cohere rerank scores are 0-1 relevance probabilities (unlike the old
        # CrossEncoder's unbounded logits), so the permissive floor is a small
        # positive number rather than a large negative one.
        #
        # A strict top-6 cutoff drops a genuinely correct chunk when the
        # document has many short, structurally-similar entries competing
        # for the same slots — e.g. a resume's current role scored lower by
        # rerank than several past roles, because a terse one-liner with no
        # surrounding sentence context ("Senior Engineer – Company, City,
        # dates") gives the reranker little to distinguish it by. Widened so
        # chat_handler's own second-pass reranking and keyword fallback get
        # a real shot at chunks rerank alone under-scored, instead of losing
        # them before they're even seen downstream.
        if i < 12 or sorted_scores[i] > 0.01:
            results.append(chunk)
            result_scores.append(sorted_scores[i])
    # Cohere's free trial key is capped at 1000 rerank/embed calls per
    # month, so every avoidable call matters. The scores computed above are
    # returned alongside the chunks so chat_handler can reuse them instead
    # of re-reranking the exact same chunks against the exact same (or a
    # sub-) query a second time right after this returns.
    if not results:
        return [sorted_chunks[0]], [sorted_scores[0]]
    return results, result_scores

# =============================================================
# CHAT HANDLER
# =============================================================
def chat_handler(query, history, chunks, images, embs, bm25):
    if history is None:
        history = []
    if not chunks or embs is None:
        history.append({"role": "assistant", "content": "⚠️ Please upload and process a PDF document first."})
        return history, "", []

    try:
        doc_vocab = set()
        doc_case_map = {}
        for c in chunks:
            doc_vocab.add(c['concept'].lower())
            for w in re.findall(r'\b[A-Za-z]{3,}\b', c.get('concept', '')):
                doc_case_map.setdefault(w.lower(), w)
            for word in re.findall(r'\b[a-zA-Z]{3,}\b', c['text'].lower()):
                doc_vocab.add(word)
                if len(doc_vocab) > 60000:
                    break
            for w in re.findall(r'\b[A-Z]{2,}\b', c['text']):
                doc_case_map.setdefault(w.lower(), w)
            if len(doc_vocab) > 60000:
                break

        corrected_words = []
        vocab_list = list(doc_vocab)
        for word in query.lower().split():
            clean_w = word.strip(".,?!;:'\"()[]{}<>")
            if clean_w in doc_vocab or len(clean_w) <= 4:
                corrected_words.append(doc_case_map.get(clean_w, clean_w))
                continue
            matches = difflib.get_close_matches(clean_w, vocab_list, n=1, cutoff=0.9)
            if matches:
                corrected_words.append(doc_case_map.get(matches[0], matches[0]))
            else:
                corrected_words.append(clean_w)
        search_query = " ".join(corrected_words)

        query_lower = search_query.lower()
        query_words_set = set(query_lower.split())
        visual_keywords = {"picture", "image", "diagram", "figure", "photo", "show", "visual", "pic", "draw", "schematic", "map", "chart", "graph"}
        question_keywords = {"what", "how", "where", "why", "when", "who", "which", "explain", "advantages", "disadvantages", "adv", "define", "describe", "difference", "compare"}
        table_query_words = {
            "table", "chart", "specification", "specifications", "spec", "specs",
            "terminal", "terminals", "quick", "checks", "fault", "batching",
            "flowmeter", "rate", "product", "relay", "modbus", "troubleshooting"
        }
        is_table_like_query = any(w in query_lower for w in table_query_words)

        # "Summary"/"overview" requests were previously misrouted into
        # STAGE3_GENERAL, which treats the query as a TOPIC NAME to search
        # the document for — so it would literally search for the word
        # "summary" inside the document's own text, find nothing, and answer
        # "No info in document." This is a distinct intent (describe the
        # WHOLE document) and gets its own retrieval strategy below.
        summary_keywords = {"summary", "summarize", "summarise", "overview", "gist",
                             "tldr", "brief", "recap", "synopsis", "abstract"}
        is_summary_query = (
            any(sk in query_words_set for sk in summary_keywords)
            or "key points" in query_lower or "main points" in query_lower
            or "in short" in query_lower
        )

        is_stage1_visual = any(vk in query_words_set for vk in visual_keywords)
        is_stage2_question = any(qk in query_words_set for qk in question_keywords) or "?" in query_lower or is_table_like_query

        # Hybrid query understanding: the keyword rules above are fast and
        # free, and correct for most questions, but they can mis-fire (two
        # signals true at once, e.g. a visual keyword AND a question word) or
        # under-fire (none of the tracked keywords present, silently falling
        # through to the STAGE3_GENERAL default). Only in those ambiguous
        # cases — not every query — fall back to one small LLM call to
        # actually classify the intent, the same way hybrid_retrieve()
        # combines two complementary signals instead of trusting either
        # alone. If the call fails or returns something unparseable, the
        # keyword-based result above is kept as-is.
        _signal_count = sum([is_summary_query, is_stage1_visual, is_stage2_question])
        if _signal_count == 0 or _signal_count >= 2:
            try:
                _cls_raw = llm_generate(
                    [{
                        "role": "user",
                        "content": (
                            "Classify the intent of this question about a technical PDF "
                            "document into EXACTLY ONE of these labels:\n"
                            "SUMMARY - asks for an overview/summary of the whole document\n"
                            "VISUAL - asks to see or explain a specific image, diagram, figure, or picture\n"
                            "QUESTION - asks a specific factual question with a definite answer\n"
                            "GENERAL - asks for everything the document says about a named topic\n\n"
                            f"Question: {query}\n\n"
                            "Reply with ONLY the single label word, nothing else."
                        ),
                    }],
                    max_tokens=10,
                    temperature=0.0,
                )
                _cls = re.sub(r"[^A-Z]", "", (_cls_raw or "").strip().upper())
                if _cls in {"SUMMARY", "VISUAL", "QUESTION", "GENERAL"}:
                    is_summary_query = _cls == "SUMMARY"
                    is_stage1_visual = _cls == "VISUAL"
                    is_stage2_question = _cls == "QUESTION"
                    print(f"[QUERY UNDERSTANDING] Ambiguous ({_signal_count} keyword signals) -> LLM classified as {_cls}")
            except Exception as _e:
                print(f"[QUERY UNDERSTANDING] LLM classification fallback failed, keeping keyword-based result: {_e}")

        if is_summary_query:
            mode = "STAGE0_SUMMARY"
            max_context = 30
            system_prompt = (
                "You are a technical assistant summarizing a plant/engineering document. "
                "Using ONLY the provided CONTEXT (representative excerpts sampled across "
                "the whole document), write a clear, organized summary covering:\n"
                "- What the document is about (its overall subject/purpose)\n"
                "- The main sections/topics/systems it covers\n"
                "- Key components, procedures, or specifications it describes\n"
                "- Any especially important warnings or figures, if present\n\n"
                "STRICT RULES:\n"
                "1. Base the summary only on the CONTEXT given — do not invent content "
                "the excerpts don't support.\n"
                "2. Organize with short headers or bullet points, not one long paragraph.\n"
                "3. Keep it a genuine overview, not an exhaustive dump of every detail.\n"
                "4. Cite [Page X] after major points where useful.\n"
                "5. NO OUTSIDE KNOWLEDGE."
            )
        elif is_stage1_visual:
            mode = "STAGE1_VISUAL"
            max_context = 7
            system_prompt = (
                "You are a strict technical assistant. You must ONLY use the provided CONTEXT.\n"
                "The user is asking about a specific visual (image, diagram, picture, graph, chart, etc.) "
                "and wants it properly explained, not just located.\n"
                "1. Explain what the visual depicts: its subject, the components/parts/axes/labels it "
                "shows, and any values, trends, or relationships that are described in the context.\n"
                "2. If the context gives a caption or surrounding text for the visual, use it to explain "
                "what the reader is looking at in plain terms, as if walking them through the image.\n"
                "3. Use bullet points if there are multiple distinct elements to explain.\n"
                "4. If the visual or topic is not in the context, say exactly: 'No info in document.'\n"
                "5. Cite with [Page X] after each fact.\n"
                "6. NO OUTSIDE KNOWLEDGE. NO HALLUCINATION. Do not guess at details the context does not "
                "actually describe — explain only what is supported by the context."
            )
        elif is_stage2_question:
            mode = "STAGE2_QUESTION"
            max_context = 8
            system_prompt = (
                "You are a STRICT document-grounded PDF assistant. Use ONLY the provided CONTEXT.\n"
                "Do not use memory, training knowledge, assumptions, or information from other documents.\n\n"
                "CRITICAL RULES:\n"
                "1. Every fact in the answer must be directly supported by the provided CONTEXT.\n"
                "2. If NOTHING in the CONTEXT is relevant to the question, say exactly: No info in document.\n"
                "2b. EXCEPTION for 'why'/'what is the reason'/'what causes' questions: if the CONTEXT states "
                "the directly relevant rule, requirement, or fact but does NOT explain the reason behind it, "
                "do NOT say 'No info in document' — instead say the document doesn't explain why, then state "
                "the relevant rule/fact exactly as written in the CONTEXT. Never invent a reason that isn't "
                "in the CONTEXT.\n"
                "3. Do NOT invent product names, model numbers, relay names, register names, constants, capacities, or specifications.\n"
                "4. Do NOT mix information from different tables, pages, products, manuals, or sections.\n"
                "5. If the user asks about a table, answer ONLY from the table whose title/heading matches the user question.\n"
                "6. If multiple unrelated tables are present in CONTEXT, ignore all tables that do not match the asked topic.\n"
                "7. For product specifications, only report rows that appear under the Product specifications table.\n"
                "8. Copy numbers, units, names, headings, and technical terms exactly as written in the CONTEXT.\n"
                "9. Cite [Page X] after every bullet or fact.\n"
                "10. Keep the answer concise and do not add explanations beyond the document.\n\n"
                "ANSWER FORMAT:\n"
                "- Use bullet points for multiple facts.\n"
                "- If answering from a table, preserve the table topic and row meaning.\n"
                "- If unsure, say: No info in document."
            )
        else:
            mode = "STAGE3_GENERAL"
            max_context = 12
            system_prompt = (
                "You are a strict technical assistant. The user gave a TOPIC NAME and wants "
                "EVERYTHING the document says about it. Use ONLY the provided CONTEXT.\n\n"
                "MANDATORY STRUCTURE — produce ALL of these sections that apply:\n"
                "**Definition / Description:** 1-2 sentences quoting the document's definition.\n"
                "**Purpose / Use:** what is it used for, where it is applied.\n"
                "**Components / Units:** list EVERY component or treatment unit mentioned, with any specs.\n"
                "**Design Criteria / Parameters:** list EVERY numerical value, dimension, retention time, "
                "percentage, capacity, etc. that the document gives for THIS topic.\n"
                "**Examples / Locations:** real-world installations or examples named.\n"
                "**Advantages / Disadvantages:** any pros or cons mentioned.\n"
                "**Other Notes:** anything else the document says about the topic.\n\n"
                "STRICT RULES:\n"
                "1. BE EXHAUSTIVE. Do NOT skip details. If the document lists 5 components, list all 5. "
                "If it gives retention times for each, include them all.\n"
                "2. CRITICAL — TOPIC BOUNDARY: Only use facts from chunks whose section heading or main "
                "subject is THIS topic. If a chunk in the CONTEXT discusses a DIFFERENT system (e.g. "
                "twin drain values when asked about DEWATS), IGNORE it entirely. Do not blend systems.\n"
                "3. Numbers, units, and names must be COPIED VERBATIM from the context. Never round, "
                "never paraphrase a number.\n"
                "4. Cite [Page X] after every fact or bullet.\n"
                "5. If the topic is not in the context, output exactly: 'No info in document.'\n"
                "6. NO OUTSIDE KNOWLEDGE. NO HALLUCINATION. NO MIXING TOPICS."
            )

        # A single retrieval pass over the whole question works fine for a
        # simple, single-topic question, but dilutes badly on a compound one
        # ("what forms do I submit, AND what percentage should I apply for")
        # — both halves compete inside one query instead of each getting a
        # real shot at matching its own section of the document. Retrieving
        # once per rewritten sub-query and merging covers both halves.
        sub_queries = rewrite_query_for_search(search_query)
        if len(sub_queries) > 1:
            # Each sub-query's hybrid_retrieve() call already reranks its
            # candidates against that exact sub-query — that score IS "how
            # well does this chunk answer this specific sub-question", which
            # is exactly what's needed here. Re-running a fresh rerank pass
            # over the merged pool afterwards would just repeat that work
            # (burning more of Cohere's capped free-tier calls for the same
            # answer) and, worse, scoring against the original messy compound
            # question instead would wash out a chunk that's a perfect match
            # for only ONE sub-question — so those already-computed
            # per-sub-query scores are kept directly, taking each chunk's
            # BEST score across the sub-queries it appeared in.
            seen_ids = set()
            top_chunks = []
            chunk_scores = {}
            for sq in sub_queries:
                sq_chunks, sq_scores = hybrid_retrieve(sq, chunks, embs, bm25, top_k=25)
                for c, s in zip(sq_chunks, sq_scores):
                    key = id(c)
                    if key not in seen_ids:
                        seen_ids.add(key)
                        top_chunks.append(c)
                    chunk_scores[key] = max(chunk_scores.get(key, -1.0), s)
            text_scores = [chunk_scores[id(c)] for c in top_chunks]
        else:
            # Single-query path: hybrid_retrieve() already reranked these
            # exact chunks against this exact query, so its scores are
            # reused as-is instead of paying for a second identical rerank
            # call that would return the same ranking.
            top_chunks, text_scores = hybrid_retrieve(search_query, chunks, embs, bm25, top_k=25)
        scored_chunks = sorted(zip(top_chunks, text_scores), key=lambda x: x[1], reverse=True)

        STOP = {"what","is","the","a","an","of","and","in","to","for","with","on","by","at",
                "are","tell","me","about","please","explain","describe","define","show",
                "give","do","does","can","you","i","my","our","this","that","these","those",
                "how","why","when","where","which","who","whom","whose","used","use",
                "especially","particularly","mainly","also","there","they","them","its",
                "be","been","was","were","has","have","had","will","would","could","should"}
        raw_key_terms = [w for w in re.findall(r"[a-zA-Z]{3,}", search_query.lower()) if w not in STOP]
        # A section/figure/table number like "8.1" is dropped by the
        # alphabetic-only regex above, even though it's often the single
        # most distinguishing word in the question ("What is Table 8.1
        # about?"). Without it, a query that's otherwise just generic words
        # ("table", "about") looks entirely generic downstream and can trip
        # the is_generic_spec_query fallback meant for a totally different,
        # unnumbered kind of question.
        #
        # normalized_text() below turns "8.1" into "8 1" (every non-alnum
        # char becomes a space) before any matching happens, so the term
        # itself has to use that same "8 1" form — a "." or "-" here would
        # never match anything, since the blob it's compared against never
        # contains a literal dot or dash.
        raw_key_terms += [
            n.replace(".", " ").replace("-", " ")
            for n in re.findall(r"\d+\.\d+|\d+-\d+", search_query)
        ]
        key_terms = []
        for w in raw_key_terms:
            if w not in key_terms:
                key_terms.append(w)
        query_phrase = " ".join(key_terms)

        is_table_query = is_table_like_query

        generic_spec_words = {
            "product", "products", "specification", "specifications", "spec", "specs",
            "table", "tables", "chart", "charts", "data", "datasheet", "datasheets"
        }
        non_generic_terms = [t for t in key_terms if t not in generic_spec_words]
        is_generic_spec_query = (
            is_table_query
            and len(key_terms) > 0
            and len(non_generic_terms) == 0
        )

        def normalized_text(value):
            value = str(value or "").lower()
            value = re.sub(r"[^a-z0-9]+", " ", value)
            return re.sub(r"\s+", " ", value).strip()

        def chunk_search_blob(chunk):
            return normalized_text(f"{chunk.get('concept', '')} {chunk.get('text', '')}")

        def phrase_matches_blob(blob):
            if not query_phrase:
                return False
            phrase_re = r"\b" + r"\s+".join(re.escape(t) + r"s?" for t in key_terms) + r"\b"
            return re.search(phrase_re, blob) is not None

        def term_variants(term):
            variants = {term}
            if term.endswith("ies") and len(term) > 4:
                variants.add(term[:-3] + "y")
            if term.endswith("es") and len(term) > 4:
                variants.add(term[:-2])
            if term.endswith("s") and len(term) > 3:
                variants.add(term[:-1])
            else:
                variants.add(term + "s")
                variants.add(term + "es")
            return variants

        def key_term_hits(chunk):
            if not key_terms:
                return 1
            blob = chunk_search_blob(chunk)
            hits = 0
            for t in key_terms:
                if any(re.search(r"\b" + re.escape(v) + r"\b", blob) for v in term_variants(t)):
                    hits += 1
            return hits

        def chunk_heading_matches(chunk):
            if not key_terms:
                return True
            concept_l = normalized_text(chunk.get("concept", ""))
            return phrase_matches_blob(concept_l) or any(
                any(re.search(r"\b" + re.escape(v) + r"\b", concept_l) for v in term_variants(t))
                for t in key_terms
            )

        def lexical_score(chunk):
            blob = chunk_search_blob(chunk)
            score = key_term_hits(chunk)
            if phrase_matches_blob(blob):
                score += 4
            if chunk_heading_matches(chunk):
                score += 3
            if chunk.get("type") in {"table", "image_meta"}:
                score += 1
            return score

        def table_topic_matches(chunk):
            if not is_table_query or not key_terms:
                return True

            concept_l = normalized_text(chunk.get("concept", ""))
            text_l_raw = str(chunk.get("text", ""))
            text_l = text_l_raw.lower()
            blob = normalized_text(f"{chunk.get('concept', '')} {chunk.get('text', '')}")

            if is_generic_spec_query:
                exact_anchor = (
                    re.search(r"\bproduct\s+specifications?\b", concept_l) is not None
                    or re.search(r"\bproduct\s+specifications?\b", blob[:500]) is not None
                )
                has_spec_content = (
                    chunk.get("type") == "table"
                    or "parameter" in text_l
                    or "nominal" in text_l
                    or re.search(r"\d+\s*(?:mm|kg/cm|bar|°c|˚c|m/s|psi|hz|v|a|w)\b", text_l) is not None
                )
                return exact_anchor and has_spec_content

            hits = sum(1 for t in key_terms if re.search(r"\b" + re.escape(t) + r"s?\b", blob))
            required_hits = max(1, min(len(key_terms), 2))
            return hits >= required_hits

        if is_table_query:
            scored_chunks = [(c, s) for c, s in scored_chunks if table_topic_matches(c)]

        # Cohere rerank scores are 0-1 relevance probabilities (unlike the old
        # CrossEncoder's unbounded logits), so these floors are small positive
        # numbers that preserve the old strictness ordering (STAGE2 tightest,
        # STAGE1 most permissive) rather than large negative ones.
        if mode == "STAGE2_QUESTION":
            RERANK_FLOOR = 0.02
            text_min = max(1, len(key_terms) // 2) if key_terms else 0
        elif mode == "STAGE3_GENERAL":
            RERANK_FLOOR = 0.01
            text_min = 1
        else:
            RERANK_FLOOR = 0.005
            text_min = 1 if key_terms else 0

        def chunk_passes(c, s):
            if not key_terms:
                return True
            lx = lexical_score(c)
            if lx >= max(2, min(len(key_terms), 2)):
                return True
            # A chunk with little/no literal keyword overlap used to be
            # rejected outright even when Cohere's rerank was highly
            # confident it's the right match — the keyword check was an
            # equal gate alongside semantic relevance, not a secondary
            # signal. A high-confidence score (> 0.5) is now trusted on its
            # own, so a semantically-right but differently-worded chunk
            # isn't thrown out just for not repeating the question's words.
            if s > 0.5:
                return True
            return s > RERANK_FLOOR and (chunk_heading_matches(c) or key_term_hits(c) >= text_min)

        filtered = [(c, s) for c, s in scored_chunks if chunk_passes(c, s)]

        if key_terms:
            fallback_candidates = [(c, lexical_score(c)) for c in chunks]
            if is_table_query:
                fallback_candidates = [(c, lx) for c, lx in fallback_candidates if table_topic_matches(c)]
            fallback_candidates = [(c, lx) for c, lx in fallback_candidates if lx >= max(2, min(len(key_terms), 2))]
            fallback_candidates.sort(key=lambda x: (x[1], -int(x[0].get("page", 10**9))), reverse=True)
            fallback_chunks = [c for c, _ in fallback_candidates[:max_context * 3]]
            seen = {(id(c), c.get("page"), c.get("type"), c.get("text", "")[:80]) for c, _ in filtered}
            for c in fallback_chunks:
                key = (id(c), c.get("page"), c.get("type"), c.get("text", "")[:80])
                if key not in seen:
                    filtered.append((c, 0.0))
                    seen.add(key)

        if is_table_query:
            filtered = [(c, s) for c, s in filtered if table_topic_matches(c)]

        topic_missing = len(filtered) == 0
        if topic_missing:
            final_top_chunks = []
        else:
            final_top_chunks = [c for c, _ in filtered[:max_context]]

        if mode == "STAGE0_SUMMARY":
            # A summary needs breadth across the WHOLE document, not the
            # keyword-driven retrieval above (which is built to find chunks
            # about a specific named topic, not to sample broadly). Evenly
            # sample chunks by position so early/middle/late sections are all
            # represented, instead of using whatever happened to rerank
            # highest against the literal words "summary"/"overview".
            text_like = [c for c in chunks if c.get("type") in ("text", "table")]
            pool = text_like if text_like else chunks
            sample_n = min(max_context, len(pool))
            step = max(1, len(pool) // sample_n) if sample_n else 1
            final_top_chunks = pool[::step][:sample_n]
            topic_missing = len(final_top_chunks) == 0

        final_rel_imgs = []
        final_rel_tabs = []
        if not topic_missing:
            if images and mode in {"STAGE1_VISUAL", "STAGE3_GENERAL"}:
                # Include each image's OCR'd text alongside its caption when
                # deciding WHICH image to show — not just for matching purposes.
                # Without this, an image could be correctly found and described
                # in the answer text (which does use OCR text, via its chunk)
                # while the image itself never gets picked to display, because
                # this selection step only saw the caption. im['caption'] alone
                # still drives what's displayed under the image, unchanged.
                # When the question names an explicit figure number ("Show me
                # figure 8.2"), match it directly against captions rather
                # than leaning on semantic rerank alone — testing found that
                # a "Figure 8.2" caption and an unrelated "Table 8.2" (or a
                # page footer like "8 - 2") aren't reliably told apart by
                # rerank score, since they share the digits and the same
                # document-wide vocabulary. That pulled a wrong extra image
                # into most explicit figure-number lookups. An exact digit
                # match on "Figure N" is unambiguous, so it skips the fuzzy
                # scoring path entirely when one is found.
                fig_num_match = (
                    re.search(r"\bfig(?:ure)?\.?\s*(\d+(?:[.\-]\d+)?)\b", query.lower())
                    if mode == "STAGE1_VISUAL" else None
                )
                exact_fig_matches = []
                if fig_num_match:
                    fig_num = fig_num_match.group(1).replace("-", ".")
                    exact_fig_matches = [
                        im for im in images
                        if re.search(r"\bfigure\s*" + re.escape(fig_num) + r"\b",
                                      im.get('caption', ''), flags=re.I)
                    ]

                if exact_fig_matches:
                    final_rel_imgs = exact_fig_matches[:1]
                else:
                    img_captions = [
                        f"{im['caption']} {im.get('ocr_text', '')}".strip()
                        for im in images
                    ]
                    img_scores = cohere_rerank(search_query, img_captions)
                    scored_imgs = sorted(zip(images, img_scores), key=lambda x: x[1], reverse=True)
                    # STAGE1_VISUAL used to cap at 1 image with a strict 0.5 floor, which
                    # meant a genuine "explain this diagram" question would often come back
                    # empty. Widened so a relevant visual is more reliably found and shown.
                    #
                    # STAGE3_GENERAL previously used limit=10/floor=0.05 — since the
                    # document's overarching subject (e.g. "decentralized sewerage")
                    # nominally matches almost every image in it, a broad topic
                    # question cleared that near-zero floor with nearly the whole
                    # image set, dumping 10 loosely-related images under a text
                    # answer that didn't need any of them. Brought in line with
                    # STAGE1_VISUAL's stricter floor + relative-gap filter below.
                    limit = 3 if mode == "STAGE1_VISUAL" else 4
                    floor = 0.25 if mode == "STAGE1_VISUAL" else 0.15
                    top_candidates = [(im, score) for im, score in scored_imgs[:limit] if score > floor]
                    if top_candidates:
                        # A question wants the images that are actually relevant, not
                        # a padded set — a 2nd/3rd/4th image only earns its place if
                        # it's genuinely close to the best match, not merely above
                        # the same fixed floor. Without this, a weakly-related image
                        # sharing generic document-wide vocabulary with the real
                        # match can slip in as a false positive just to fill the slot.
                        best_score = top_candidates[0][1]
                        # A near-exact caption match (score >= 0.95 — e.g. the question
                        # quotes a figure's own caption almost verbatim, like "Schematic
                        # of the twin drain decentralized sewerage") is a strong signal
                        # only ONE figure is being asked about. The normal 75% gap is
                        # still loose enough for a thematically-close sibling figure in
                        # the same subsection (like Figure 8.10 sitting right next to
                        # Figure 8.9) to ride along — tighten to 90% when the top match
                        # is this confident.
                        gap_ratio = 0.9 if best_score >= 0.95 else 0.75
                        top_candidates = [
                            (im, score) for im, score in top_candidates
                            if score >= best_score * gap_ratio
                        ]
                    final_rel_imgs = [im for im, _ in top_candidates]

            # Table data is attached whenever the question is table-shaped (asking
            # about/showing a specific table), not only in the exhaustive STAGE3
            # topic-dump mode — so "explain this table" / "show me the spec table"
            # gets the real table alongside the narrated answer.
            if mode == "STAGE3_GENERAL" or is_table_query:
                rel_tabs = [c for c in chunks if c['type'] == 'table']
                if is_table_query and not is_generic_spec_query:
                    rel_tabs = [t for t in rel_tabs if table_topic_matches(t)]
                if rel_tabs:
                    tab_docs = [t['text'][:500] for t in rel_tabs]
                    tab_scores = cohere_rerank(search_query, tab_docs)
                    scored_tabs = sorted(zip(rel_tabs, tab_scores), key=lambda x: x[1], reverse=True)
                    tab_limit = 8 if mode == "STAGE3_GENERAL" else 3
                    tab_floor = 0.01 if mode == "STAGE3_GENERAL" else 0.03
                    final_rel_tabs = [t for t, score in scored_tabs[:tab_limit] if score > tab_floor]

        if final_rel_tabs:
            # Guarantee the LLM's own context includes whatever table is about
            # to be shown as "Data Evidence" — these were previously found by
            # two independent searches (the general retrieval above vs. this
            # table-specific rerank), which could disagree: the LLM would say
            # "No info in document" while a clearly relevant table got shown
            # anyway. Prepended (not appended) so char_limit truncation below
            # trims less-important chunks first, never this guaranteed table.
            existing_keys = {(c.get("page"), c.get("type"), c.get("text", "")[:80]) for c in final_top_chunks}
            must_include = [
                t for t in final_rel_tabs
                if (t.get("page"), t.get("type"), t.get("text", "")[:80]) not in existing_keys
            ]
            final_top_chunks = must_include + final_top_chunks

        if topic_missing:
            context_str = "(No relevant passages were found in the document for this query.)"
        else:
            if mode == "STAGE2_QUESTION":
                # Was 6000 — testing found real, on-topic content routinely
                # sitting at 9,000-14,000+ chars once several same-page
                # candidate chunks (a generic heading like "Norms" repeated
                # across a whole document section) rank ahead of the chunk
                # that actually answers the question. The old limit silently
                # cut that chunk out before the LLM ever saw it, producing a
                # confident "No info in document" for content that's really
                # there. Raised to match STAGE3_GENERAL's existing budget.
                char_limit = 16000
            elif mode == "STAGE3_GENERAL":
                char_limit = 16000
            elif mode == "STAGE0_SUMMARY":
                char_limit = 16000
            else:
                char_limit = 9000
            context_parts = [f"--- [SOURCE: Page {c['page']} | Section: {c['concept']}] ---\n{c['text']}" for c in final_top_chunks]
            context_str = "\n\n".join(context_parts)[:char_limit]

        messages = [{"role": "system", "content": system_prompt}]
        messages.append({"role": "user", "content": f"CONTEXT:\n{context_str}\n\nQUESTION: {query}"})

        if topic_missing:
            ans = "No info in document."
        else:
            # STAGE3_GENERAL and STAGE0_SUMMARY have to synthesize across a
            # dozen-plus chunks into one coherent answer, not just locate a
            # single fact — the default small/fast model noticeably
            # under-synthesizes on that job. Reach for a bigger model FIRST
            # for these two modes specifically, instead of only falling
            # back to it once the small one fails.
            synth_modes = {"STAGE3_GENERAL", "STAGE0_SUMMARY"}
            if mode == "STAGE2_QUESTION":
                llm_max = 450
            elif mode == "STAGE3_GENERAL":
                llm_max = 1200
            elif mode == "STAGE0_SUMMARY":
                llm_max = 900
            else:
                llm_max = 700
            prefer = "Groq-gptoss-120b" if mode in synth_modes else None
            ans = llm_generate(messages, max_tokens=llm_max, temperature=0.0, prefer=prefer)

            if is_table_query and ans and "no info in document" not in ans.lower():
                context_l_for_guard = context_str.lower()
                hallucination_markers = [
                    "mitsubishi", "programmable controller", "input relay", "output relay",
                    "internal relay", "latch relay", "link relay", "annunciator",
                    "step relay", "data register", "special register", "file register",
                    "index register", "interrupt pointer", "module access device",
                    "cpu module", "din rail", "mac address", "ph sensor", "orp sensor",
                    "tds sensor", "rtd", "conductivity sensor"
                ]
                bad_markers = [m for m in hallucination_markers if m in ans.lower() and m not in context_l_for_guard]
                if bad_markers:
                    print(f"[TABLE GUARD] Rejected hallucinated answer markers: {bad_markers}")
                    ans = "No info in document."

            if mode == "STAGE2_QUESTION" and ans and "no info in document" not in ans.lower():
                # A couple of free-tier models write the citation using
                # full-width/CJK brackets ("【Page 13】") instead of ASCII
                # ("[Page 13]") — matching only "[" "]" made the verifier
                # blind to those citations entirely, so it flagged a
                # genuinely-cited, correct number as an unverifiable
                # "hallucination" and rejected an otherwise-fine answer.
                # A citation bracket can hold more than one page ("[Page 13,
                # Page 16]"), not just one — matching a single \d+ per
                # bracket missed every page after the first comma, so a
                # perfectly real second citation like the "13" here got
                # treated as an unverifiable number and the whole answer was
                # rejected. Pull every number out of each bracketed span
                # that mentions "Page" instead of assuming one per bracket.
                citation_spans = re.findall(r"[\[【][^\[\]【】]*?Page[^\[\]【】]*?[\]】]", ans, flags=re.I)
                cited_pages = set()
                for span in citation_spans:
                    cited_pages.update(re.findall(r"\d+", span))
                verify_chunks = list(final_top_chunks)
                if cited_pages:
                    for c in chunks:
                        if str(c.get("page", "")) in cited_pages and c not in verify_chunks:
                            verify_chunks.append(c)
                verify_text = " ".join(c["text"] for c in verify_chunks).lower()

                answer_numbers = re.findall(r"\d+(?:[.,]\d+)*", ans)
                missing_numbers = []
                for n in answer_numbers:
                    n_low = n.lower()
                    if n_low in cited_pages:
                        continue
                    if re.search(r"(?:figure|table|section|chapter|appendix|fig\.?)\s*" + re.escape(n_low),
                                 ans, flags=re.I):
                        continue
                    if re.search(r"(?<!\d)" + re.escape(n_low) + r"(?!\d)", verify_text):
                        continue
                    missing_numbers.append(n)

                if missing_numbers:
                    print(f"[VERIFIER] Numbers in answer NOT found in on-topic chunks: {missing_numbers}")
                    print(f"[VERIFIER] Verified against {len(verify_chunks)} chunks "
                          f"({len(verify_text)} chars). Cited pages: {cited_pages or 'none'}")
                    ans = (
                        "⚠️ **Could not verify answer against the document.**\n\n"
                        f"The model produced a number ({', '.join(missing_numbers)}) "
                        "that does not appear in the relevant source passages. "
                        "This may indicate a hallucination. Please rephrase your question "
                        "or check the document directly."
                    )

            # The LLM is instructed to refuse (say "No info in document") rather
            # than guess when several retrieved tables plausibly match the
            # question but disagree with each other — e.g. two "wiring colour
            # code" tables for different equipment models with different
            # colours for the same signal names. That refusal is the SAFE
            # outcome (picking the wrong one could mean genuinely wrong wiring
            # advice), but a bare "No info in document" leaves the user with
            # nothing. If there were 2+ relevant tables in the context the LLM
            # actually saw, surface them instead so the user can pick the one
            # that matches their equipment.
            if (
                not final_rel_tabs
                and ans.strip().lower() == "no info in document."
            ):
                seen_tk = set()
                ambiguous_tables = []
                for c in final_top_chunks:
                    if c.get("type") != "table":
                        continue
                    key = (c.get("page"), c.get("text", "")[:80])
                    if key in seen_tk:
                        continue
                    seen_tk.add(key)
                    ambiguous_tables.append(c)
                if len(ambiguous_tables) >= 2:
                    final_rel_tabs = ambiguous_tables[:4]
                    ans = (
                        "No info in document.\n\n"
                        "I did find more than one table that could be related, but they "
                        "give different values for the same signals — I can't tell which "
                        "one applies without more context. Check the tables below and use "
                        "the one that matches your equipment/model."
                    )

            # A prompt instruction alone ("if the document states the rule but
            # not the reason, say so instead of refusing") wasn't reliable —
            # tested it and small free models kept defaulting to a bare "No
            # info in document" even with the relevant rule sitting right in
            # their context. This does it in code instead: when retrieval
            # genuinely found something on-topic (topic_missing is False) for
            # a why/reason-type question, ask a second, narrowly-scoped
            # question — just state the relevant rule, don't invent a reason
            # — rather than leaving the user with nothing.
            if (
                ans.strip().lower() == "no info in document."
                and not topic_missing
                and re.search(r"\bwhy\b|\breason\b|what causes", query.lower())
            ):
                followup_messages = [
                    {"role": "system", "content": (
                        "You are a strict document-grounded assistant. The user asked a "
                        "'why' question but the CONTEXT below does not explain the reason "
                        "— it only states a rule, requirement, or fact. Do NOT invent a "
                        "reason. In 1-2 sentences, state the directly relevant rule/fact "
                        "from the CONTEXT, copied or closely paraphrased. Start your reply "
                        "with: 'The document does not explain why, but it states:'. If "
                        "nothing in the CONTEXT is actually relevant to the question at "
                        "all, reply with exactly: No info in document."
                    )},
                    {"role": "user", "content": f"CONTEXT:\n{context_str}\n\nQUESTION: {query}"},
                ]
                try:
                    followup = llm_generate(followup_messages, max_tokens=200, temperature=0.0)
                    if followup and followup.strip():
                        ans = followup.strip()
                except Exception:
                    pass  # keep the original "No info in document." on failure

        # Page citations like "[Page 3]" are kept in `ans` up to this point
        # because the STAGE2 verifier above (and the table hallucination
        # guard) rely on them to cross-check the LLM's claims against the
        # actual source chunks. Strip them from the text the user sees —
        # matching both ASCII brackets and the full-width "【...】" brackets
        # some free models use instead, and multi-page citations that repeat
        # the word "Page" per number ("[Page 13, Page 16]") rather than just
        # listing bare numbers after the first ("[Page 13, 16]").
        ans = re.sub(r"\s*[\[【][^\[\]【】]*?Page[^\[\]【】]*?[\]】]", "", ans, flags=re.I).strip()

        tables_md = ""
        if final_rel_tabs:
            tables_md = "\n\n### 📊 Data Evidence\n"
            # The page-number source line is only shown when there's more than
            # one candidate table — that's when it's actually needed, to tell
            # apart tables that otherwise look the same (e.g. two "wiring
            # colour code" tables for different equipment). For a single
            # confident table it's just clutter.
            show_source = len(final_rel_tabs) > 1
            for t in final_rel_tabs:
                # t['text'] carries an internal "### [TABLE DATA]" tag used only to
                # help the LLM recognize table chunks in its context — strip it here
                # so it doesn't leak into the user-visible answer.
                clean_table_text = re.sub(r"^###\s*\[TABLE DATA\]\s*\n?", "", t['text'])
                tables_md += f"\n{clean_table_text}\n"
                if show_source:
                    tables_md += f"\n*(Source: Page {t['page']})*\n"
                else:
                    tables_md += "\n"

        image_md = ""
        if final_rel_imgs:
            image_md += "\n\n### 🖼 Visual Evidence\n\n<div style='display:flex;flex-wrap:wrap;gap:14px;'>"
            for im in final_rel_imgs:
                dc = im['caption'][:120] + "..." if len(im['caption']) > 120 else im['caption']
                # Served via /image/<id> (a short URL) rather than embedded as
                # an inline base64 data: URI — a large inline data URI (tens
                # of thousands of characters, one unbroken "word") was
                # silently breaking in the frontend's Markdown/HTML parser,
                # producing an empty <img src> and no visible image even
                # though the underlying image data was always valid.
                img_url = f"/image/{im['id']}"
                image_md += (
                    "<div style='flex:1 1 280px;max-width:360px;background:#fff;border-radius:10px;padding:8px;'>"
                    f"<a href='{img_url}' target='_blank'>"
                    f"<img src='{img_url}' "
                    "style='width:100%;height:auto;border-radius:8px;display:block;' />"
                    "</a>"
                    f"<div style='font-size:12px;color:#0f172a;margin-top:6px;'>{dc}</div>"
                    "</div>"
                )
            image_md += "</div>\n"

        final_answer = ans + tables_md + image_md
        try:
            db.log_chat(query, final_answer, "PDF Document")
        except Exception:
            pass
        history.append({"role": "user", "content": query})
        history.append({"role": "assistant", "content": final_answer})
        return history, "", final_rel_imgs

    except Exception as e:
        traceback.print_exc()
        err = str(e)
        if "all llm providers failed" in err.lower():
            msg = "❌ **Cloud LLM unavailable.** All configured providers (OpenRouter/Groq/HF) failed — check API keys and network connectivity."
        else:
            msg = f"❌ **System Error:** {err}"
        history.append({"role": "assistant", "content": msg})
        return history, "", []


# =============================================================
# ENGINE STATE  (in-process; one PDF loaded at a time)
# =============================================================
ENGINE = {
    "chunks": [],
    "images": [],
    "embs": None,
    "bm25": None,
    "status": "📤 Upload PDF",
    "badge": "⚠️ Pending",
    "faq": ["", "", "", "", ""],
}

# --------- Background-job progress (for /process_pdf streaming) -----------
# Single-user app, so one shared progress dict is fine.
PROGRESS = {
    "state":     "idle",     # idle | running | done | error
    "percent":   0.0,
    "desc":      "",
    "job_id":    "",
    "filename":  "",
    "started_at": 0.0,
    "result":    None,        # populated when state == "done"
    "error":     None,        # populated when state == "error"
}
_PROGRESS_LOCK = threading.Lock()


def _make_progress_callable():
    """Returns a callable matching the (percent, desc=...) shape used
    throughout extract_pdf_comprehensive — writes into PROGRESS so the
    frontend's poller can show it."""
    def _cb(pct=None, desc=None, **_):
        with _PROGRESS_LOCK:
            if pct is not None:
                try:
                    PROGRESS["percent"] = float(max(0.0, min(1.0, pct)))
                except Exception:
                    pass
            if desc is not None:
                PROGRESS["desc"] = str(desc)
    return _cb


def _build_engine_from_pdf(path: str, progress=_NoopProgress()):
    chunks, images = extract_pdf_comprehensive(path, progress)
    progress(0.92, desc="Building search index...")
    texts = [c["text"] for c in chunks]
    embs = cohere_embed(texts, input_type="search_document")
    bm25 = BM25Okapi([t.lower().split() for t in texts])
    try:
        with open("engine_cache.pkl", "wb") as f:
            pickle.dump({
                "version": CACHE_VERSION,
                "chunks": chunks, "images": images, "embs": embs, "bm25": bm25
            }, f)
    except Exception:
        pass

    questions = generate_pdf_faq_questions(chunks)
    while len(questions) < 5:
        questions.append("")
    return chunks, images, embs, bm25, questions[:5]


def _try_load_cache():
    if not os.path.exists("engine_cache.pkl"):
        return False
    try:
        with open("engine_cache.pkl", "rb") as f:
            d = pickle.load(f)
        if d.get("version") != CACHE_VERSION:
            try:
                os.remove("engine_cache.pkl")
            except Exception:
                pass
            return False
        ENGINE["chunks"] = d["chunks"]
        ENGINE["images"] = d["images"]
        ENGINE["embs"] = d["embs"]
        ENGINE["bm25"] = d["bm25"]
        # Backfill: caches built before the /image/<id> endpoint existed
        # won't have an 'id' on each image. Patch it in here rather than
        # bumping CACHE_VERSION and forcing a full re-upload — the expensive
        # part (embeddings, captions, OCR) is unaffected and worth keeping.
        for im in ENGINE["images"]:
            if not im.get("id"):
                im["id"] = uuid.uuid4().hex[:16]
        ENGINE["status"] = "✅ Engine Ready (Cached)"
        ENGINE["badge"] = "✔️ Active"
        questions = generate_pdf_faq_questions(d["chunks"])
        while len(questions) < 5:
            questions.append("")
        ENGINE["faq"] = questions[:5]
        return True
    except Exception:
        return False


# =============================================================
# FASTAPI APP
# =============================================================
app = FastAPI(title="Plant Document RAG Chatbot API")

# Permissive CORS so the React dev server (and any deployed frontend) can call this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Large technical manuals can run to tens of thousands of pages; default to a
# generous 4 GB cap, overridable via MAX_UPLOAD_MB for deployments that need more.
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_MB", 4096)) * 1024 * 1024


@app.middleware("http")
async def limit_upload_size(request: Request, call_next):
    if request.method == "POST" and request.url.path == "/process_pdf":
        content_length = request.headers.get("content-length")
        if content_length and int(content_length) > MAX_UPLOAD_BYTES:
            return JSONResponse(status_code=413, content={"detail": "Uploaded file is too large."})
    return await call_next(request)


def _run_startup_once():
    try:
        db.init_db()
    except Exception:
        pass
    # Deliberately NOT calling _try_load_cache() here — every stop/start of
    # the backend should come up empty (no document loaded, /status reports
    # not-ready), so the frontend shows the upload screen instead of
    # silently resuming whatever PDF was last processed. engine_cache.pkl
    # is still written on upload and still read by dev/debug scripts that
    # want to inspect the last-processed document — it's only the automatic
    # resume-on-startup behavior that's disabled.
    # Self-register PID so the launcher's diagnostic accurately reflects
    # which process is *currently* serving on port 8000. The launcher's
    # Popen-returned PID can drift after manual restarts.
    try:
        pid_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                ".rag_backend.pid")
        with open(pid_path, "w") as f:
            f.write(str(os.getpid()))
    except Exception:
        pass


# Run startup work at import time, so it happens whether the app is
# launched via `python app.py` or via `uvicorn app:app`.
_run_startup_once()


@app.get("/status")
def status():
    return {
        "status": ENGINE["status"],
        "badge": ENGINE["badge"],
        "n_chunks": len(ENGINE["chunks"]),
        "n_images": len(ENGINE["images"]),
        "faq": ENGINE["faq"],
        "ready": ENGINE["embs"] is not None and len(ENGINE["chunks"]) > 0,
    }


@app.get("/faq")
def faq():
    return {"faq": ENGINE["faq"]}


@app.get("/image/{image_id}")
def get_image(image_id: str):
    """Serves an extracted image by id. Chat answers reference images via
    this endpoint (short URL) instead of embedding them inline as base64
    data: URIs — a large inline data URI (tens of thousands of characters,
    one unbroken "word") was silently breaking in the frontend's Markdown/
    HTML parsing pipeline, resulting in an empty <img src> and no visible
    image, even though the underlying image data was always valid."""
    for im in ENGINE["images"]:
        if im.get("id") == image_id:
            b64_data = im["base64"]
            if "|" in b64_data and len(b64_data.split("|", 1)[0]) <= 5:
                fmt_ext, b64_payload = b64_data.split("|", 1)
            else:
                fmt_ext, b64_payload = "jpeg", b64_data
            raw = base64.b64decode(b64_payload)
            return Response(content=raw, media_type=f"image/{fmt_ext}")
    raise HTTPException(status_code=404, detail="Image not found.")


@app.post("/process_pdf", status_code=202)
def process_pdf(file: UploadFile = File(...)):
    """
    Starts PDF processing in a background thread and returns immediately
    with a job id. Use GET /process_progress to poll status.
    """
    if not file or not file.filename:
        raise HTTPException(status_code=400, detail="Empty file upload.")
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    # Refuse to start a second job while one is already running.
    with _PROGRESS_LOCK:
        if PROGRESS["state"] == "running":
            raise HTTPException(status_code=409, detail="Another PDF is already being processed.")

    # Save the upload to a temp file FIRST (sync), before handing off to the
    # background thread — the UploadFile's underlying SpooledTemporaryFile is
    # closed once the request handler returns. Streamed in chunks (not a
    # single .read()) so a multi-GB PDF doesn't sit fully buffered in RAM.
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    shutil.copyfileobj(file.file, tmp, length=1024 * 1024)
    tmp.close()
    filename = file.filename

    job_id = uuid.uuid4().hex[:12]
    with _PROGRESS_LOCK:
        PROGRESS.update({
            "state":   "running",
            "percent": 0.0,
            "desc":    "Queued...",
            "job_id":  job_id,
            "filename": filename,
            "result":  None,
            "error":   None,
            "started_at": time.time(),
        })

    def _worker():
        try:
            chunks, images, embs, bm25, questions = _build_engine_from_pdf(
                tmp.name, progress=_make_progress_callable()
            )
            ENGINE["chunks"] = chunks
            ENGINE["images"] = images
            ENGINE["embs"]   = embs
            ENGINE["bm25"]   = bm25
            ENGINE["status"] = "✅ Engine Ready"
            ENGINE["badge"]  = "✔️ Active"
            ENGINE["faq"]    = questions
            result = {
                "status": ENGINE["status"],
                "badge":  ENGINE["badge"],
                "n_chunks": len(chunks),
                "n_images": len(images),
                "faq": questions,
                "message": f"✅ **System Initialized!** Indexed {len(chunks)} chunks and {len(images)} visuals.",
            }
            with _PROGRESS_LOCK:
                PROGRESS.update({
                    "state": "done",
                    "percent": 1.0,
                    "desc": "Complete",
                    "result": result,
                })
        except Exception as e:
            traceback.print_exc()
            ENGINE["status"] = f"❌ Error: {e}"
            ENGINE["badge"]  = "❌ Error"
            with _PROGRESS_LOCK:
                PROGRESS.update({
                    "state": "error",
                    "desc": f"Error: {e}",
                    "error": str(e),
                })
        finally:
            try:
                os.remove(tmp.name)
            except Exception:
                pass

    threading.Thread(target=_worker, daemon=True).start()

    return {"job_id": job_id, "state": "running"}


@app.get("/process_progress")
def process_progress():
    """Returns the current progress for the active (or last completed) job."""
    with _PROGRESS_LOCK:
        # shallow copy so we can return safely without holding the lock
        snap = dict(PROGRESS)
    return snap


class ChatRequest(BaseModel):
    query: str
    history: Optional[List[Dict]] = None


@app.post("/chat")
def chat(payload: ChatRequest):
    if not payload.query.strip():
        raise HTTPException(status_code=400, detail="Field 'query' is required and must be a non-empty string.")

    new_history, _, rel_imgs = chat_handler(
        payload.query,
        payload.history or [],
        ENGINE["chunks"],
        ENGINE["images"],
        ENGINE["embs"],
        ENGINE["bm25"],
    )
    return {"history": new_history, "n_visuals": len(rel_imgs)}


@app.post("/reset_chat")
def reset_chat():
    return {"ok": True}


if __name__ == "__main__":
    import uvicorn
    # Single-process dev server. For production use uvicorn/gunicorn with 1
    # worker so the ENGINE state is not duplicated across processes.
    uvicorn.run(app, host="0.0.0.0", port=8000)