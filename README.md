# plant-document-rag-chatbot

PDF document Q&A chatbot for plant engineering documents. Upload a PDF and
ask questions - the backend extracts its text, tables, images, and diagrams,
indexes them with hybrid (keyword + semantic) search, and answers strictly
from that document's content, with page citations. Explicitly grounded: if
something isn't in the document, it says so instead of guessing.

## Architecture

```
frontend/  (React + Vite + TypeScript)  →  HTTP  →  backend/ (FastAPI)
                                                         │
                                    ┌────────────────────┼────────────────────┐
                                    │                     │                    │
                              PDF extraction        Retrieval            Answering
                          PyMuPDF + pdfplumber   Cohere embed +      Free-tier LLM chain:
                          (text/tables/images)    BM25 + Cohere      Groq → OpenRouter
                                    │                rerank          free models → HF
                                    │
                          Tesseract OCR (local) - recovers text baked
                          into image-based tables/charts
                                    │
                          OpenRouter free vision models - image/diagram
                          captioning
                                    │
                          SQLite (chat_logs.db) + pickle cache (engine_cache.pkl)
```

Runs entirely on **free-tier cloud APIs by default - no billing required**.
See [Cost](#cost) below.

## Requirements

- Python 3.10+
- Node.js 18+ / npm
- [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) installed
  and on `PATH` (Windows: winget install `UB-Mannheim.TesseractOCR`; Linux:
  `apt-get install tesseract-ocr`) - optional but recommended; without it,
  text embedded inside image-based tables/charts won't be recovered.
- API keys (see [Configuration](#configuration)) - all from providers with a
  genuinely free tier.

## Setup

### Backend (FastAPI RAG engine)

```bash
cd backend
python -m venv ../venv          # if not already created
../venv/Scripts/activate        # Windows; use ../venv/bin/activate on Linux/macOS
pip install -r requirements.txt
python app.py                   # starts on http://localhost:8000
# or for production (single worker - see note in app.py):
# uvicorn app:app --host 0.0.0.0 --port 8000 --workers 1
```

Create `backend/.env` with your API keys - see [Configuration](#configuration).

### Frontend (React + Vite)

```bash
cd frontend
npm install
npm run dev              # starts on http://localhost:5173
```

Then open [http://localhost:5173](http://localhost:5173), upload a PDF, and
start chatting.

Or use the one-click launcher from the project root: `start_app.bat`
(Windows) starts both servers and opens the browser.

## Configuration

Environment variables, set in `backend/.env`:

| Variable | Required | Purpose |
|---|---|---|
| `COHERE_API_KEY` | Yes | Embeddings + reranking (free trial tier) |
| `COHERE_API_KEY_BACKUP` | Recommended | Second Cohere key, used if the first is rate-limited |
| `GROQ_API_KEY` | Yes | Primary LLM answering (free tier) |
| `OPENROUTER_API_KEY` | Yes | LLM fallback + image captioning (both via free `:free` models) |
| `HF_TOKEN` / `HF_TOKEN_BACKUP` | Optional | Last-resort LLM fallback |
| `ANTHROPIC_API_KEY` | Optional, paid | Claude as primary LLM - see below |
| `REPLICATE_API_TOKEN` | Optional, paid | Captioning fallback if free vision models fail - see below |
| `ENABLE_PAID_PROVIDERS` | Optional | Set `true` to enable Claude and Replicate above. **Default: unset/false - the app never spends money.** |
| `MAX_UPLOAD_MB` | Optional | Upload size cap in MB (default 4096 = 4GB) |
| `TESSERACT_CMD` | Optional | Explicit path to `tesseract.exe`, if not on `PATH` |

## Cost

By default, every component runs on a free tier:

| Component | Provider | Tier |
|---|---|---|
| LLM answering | Groq → OpenRouter → Hugging Face | Free |
| Embeddings + reranking | Cohere | Free trial tier |
| Image/diagram captioning | OpenRouter vision models | Free (`:free` models) |
| OCR (text-in-images) | Tesseract | Local, free, no API |

Claude (Anthropic) and Replicate are both paid and **disabled unless you set
`ENABLE_PAID_PROVIDERS=true`**. Note OpenRouter's free models are capped to a
small daily quota unless the account has a small one-time balance added
(requests themselves stay $0 either way - see OpenRouter's docs on
`free-models-per-day`).

## API endpoints (backend)

| Method | Path | Description |
|--------|------|-------------|
| GET | `/status` | Engine status, chunk/image counts, FAQ questions |
| GET | `/faq` | Auto-generated FAQ questions for the current document |
| POST | `/process_pdf` | Upload + index a PDF (async, returns `job_id`) |
| GET | `/process_progress` | Poll indexing progress |
| POST | `/chat` | Send a query, get an answer (with citations, tables, images) |
| POST | `/reset_chat` | Reset conversation history |

## Known limitations

- **Single document, single tenant**: the backend holds one PDF's index in
  memory, shared globally. Uploading a new PDF replaces it for everyone -
  there's no per-user session or multi-document library.
- **No authentication**: anyone who can reach the URL can upload and chat.
- Intended for a trusted, internal deployment as-is; see
  [`deploy/DEPLOY.md`](deploy/DEPLOY.md) for production setup (systemd +
  nginx on a Linux VM).

## Production deployment

See [`deploy/DEPLOY.md`](deploy/DEPLOY.md) for a full guide (systemd
service, nginx reverse proxy, HTTPS, upload-size/timeout gotchas).
