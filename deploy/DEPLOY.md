# Deploying to a Linux VM

Written for Ubuntu/Debian. On RHEL/Rocky/Alma, swap `apt` for `dnf`/`yum` and
the package name `tesseract-ocr` becomes `tesseract`.

## 1. System packages

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip nodejs npm nginx \
    tesseract-ocr
```

`tesseract-ocr` is the one package this app needs beyond the obvious —
`pytesseract` (installed via pip below) is just a wrapper that shells out to
this binary. `apt-get install` puts it on `PATH` automatically, so no extra
config is needed — the backend code already falls back to `PATH` lookup
when it doesn't find the Windows install paths it checks first.

Verify it's on PATH:
```bash
tesseract --version
```

## 2. Get the code onto the server

```bash
sudo mkdir -p /opt/plant-document-rag-chatbot
sudo chown $USER:$USER /opt/plant-document-rag-chatbot
# copy/clone the repo into /opt/plant-document-rag-chatbot
```

## 3. Backend

```bash
cd /opt/plant-document-rag-chatbot
python3 -m venv venv
source venv/bin/activate
pip install -r backend/requirements.txt
```

Create `backend/.env` with your real API keys (same variables as in local
dev — `ANTHROPIC_API_KEY`, `COHERE_API_KEY`, `COHERE_API_KEY_BACKUP`,
`OPENROUTER_API_KEY`, `GROQ_API_KEY`, `HF_TOKEN`, `HF_TOKEN_BACKUP`,
`REPLICATE_API_TOKEN`). **Do not commit this file.**

Install and start the systemd service:
```bash
sudo cp deploy/rag-backend.service /etc/systemd/system/rag-backend.service
# edit User=, WorkingDirectory=, and the venv path inside it if your paths differ
sudo systemctl daemon-reload
sudo systemctl enable --now rag-backend
sudo systemctl status rag-backend      # should say "active (running)"
```

Note it deliberately binds to `127.0.0.1:8000`, not `0.0.0.0` — it's never
exposed to the internet directly, only nginx talks to it. It also runs with
exactly 1 worker: the uploaded PDF's index (chunks/embeddings/BM25) lives
in-process, so a second worker would not share it — see the comment at the
top of `backend/app.py`.

## 4. Frontend (build once, serve as static files)

```bash
cd /opt/plant-document-rag-chatbot/frontend
npm install
npm run build        # outputs to frontend/dist
```

There's no dev server in production — nginx serves the built `dist/` folder
directly.

## 5. nginx

```bash
sudo cp deploy/nginx.conf /etc/nginx/sites-available/rag-chatbot
sudo nano /etc/nginx/sites-available/rag-chatbot   # set server_name to your domain
sudo ln -s /etc/nginx/sites-available/rag-chatbot /etc/nginx/sites-enabled/
sudo nginx -t && sudo systemctl reload nginx
```

This config does two things the defaults would get wrong:
- **`client_max_body_size 4096m`** — nginx's default 1MB body cap would
  reject large PDF uploads with a 413 before they ever reach the backend.
- **Longer proxy timeouts** — indexing and long chat answers can take a
  while past nginx's default 60s.

## 6. HTTPS (recommended)

```bash
sudo apt install -y certbot python3-certbot-nginx
sudo certbot --nginx -d your-domain.example.com
```

## 7. Firewall

Open 80/443 (and 443 stays closed until certbot runs). Do **not** open 8000
externally — it's for nginx's internal use only.

```bash
sudo ufw allow 'Nginx Full'
```

## Redeploying after a code change

```bash
# backend change:
cd /opt/plant-document-rag-chatbot && git pull   # or however you sync code
source venv/bin/activate && pip install -r backend/requirements.txt
sudo systemctl restart rag-backend

# frontend change:
cd frontend && npm run build
# nothing to restart — nginx serves the new dist/ files immediately
```

## A note on the cache file

`backend/engine_cache.pkl` holds the currently-indexed PDF. It's versioned
(`CACHE_VERSION` in `app.py`) — a code change that alters what's stored
there (like adding OCR did) bumps that version, so old caches are
automatically discarded rather than silently served stale. You don't need to
delete it manually when redeploying.
