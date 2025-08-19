# AI-Powered Chatbot (FastAPI + Transformers + SQLite)

An intelligent, **context-aware** chatbot for customer support/FAQs.  
Tech stack: **Python**, **FastAPI**, **Transformers**, **NLTK**, **SQLite**, **SQLAlchemy**.

## Features
- Contextual chat with per-session history (keeps the last 6 turns).
- Hybrid brain: quick FAQ matcher (NLTK cosine similarity) + small Transformer chat model fallback (DialoGPT-small).
- REST API: `/api/new_session`, `/api/message`, `/api/history`.
- Frontend: minimal HTML/JS chat UI.
- SQLite logging of all interactions (sessions and messages).

## Quickstart
```bash
# 1) Create & activate a virtual env (recommended)
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 2) Install dependencies
pip install -r requirements.txt

# 3) (One-time) Download NLTK data for stopwords
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"

# 4) Run the server
uvicorn app:app --reload

# 5) Open the UI
# Navigate to http://127.0.0.1:8000 in your browser
```

> ⚠️ The first run will download a small pretrained model (**microsoft/DialoGPT-small**).  
If you want faster startup or have limited bandwidth, swap to a lighter rule-based mode in `nlp.py` (instructions inside).

## API
- `POST /api/new_session` → `{ "session_id": "<uuid>" }`
- `POST /api/message` with JSON:
  ```json
  { "session_id": "uuid", "message": "Hello", "metadata": {} }
  ```
  → `{ "reply": "Hi!", "session_id": "uuid", "tokens": {...} }`
- `GET /api/history?session_id=<uuid>` → `[{sender, text, timestamp}, ...]`

## Project Structure
```
ai_chatbot_fastapi/
├── app.py             # FastAPI app & routes
├── db.py              # DB engine/session factory
├── models.py          # SQLAlchemy ORM models
├── nlp.py             # FAQ matcher + Transformer chatbot
├── faq.json           # Seed FAQs (edit for your domain)
├── requirements.txt   # Python dependencies
└── static/
    ├── index.html     # Minimal web UI
    └── app.js        # Frontend logic
```

## Customize for Your Domain
- Update **faq.json** with your real FAQs.
- Tweak similarity threshold in `nlp.py` (`FAQ_THRESHOLD`).
- Increase/decrease context turns via `MAX_TURNS_CONTEXT` in `nlp.py`.

## Notes
- Logs live in `chatbot.db` (SQLite) created in the working directory.
- For production, consider:
  - Running behind a proper ASGI server (e.g., `hypercorn` or `gunicorn -k uvicorn.workers.UvicornWorker`).
  - Adding authentication/rate limiting.
  - Caching model in global scope (already done) and pinning dependency versions.
