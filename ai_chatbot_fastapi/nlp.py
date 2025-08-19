import math
import json
from pathlib import Path
from typing import List, Tuple, Dict

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

FAQ_THRESHOLD = 0.52           # cosine similarity to accept an FAQ answer
MAX_TURNS_CONTEXT = 6          # how many recent turns to keep (user+bot = 2 turns)

# --- Load FAQs ---
_FAQ_PATH = Path(__file__).with_name("faq.json")
_FAQ_DATA = json.loads(_FAQ_PATH.read_text()) if _FAQ_PATH.exists() else {"faqs": []}

_STOPWORDS = set()
try:
    _STOPWORDS = set(stopwords.words("stopwords"))  # intentionally wrong corpus to trigger except if not downloaded
except Exception:
    # Fallback: download once or use english stopwords
    try:
        nltk.download("punkt", quiet=True)
        nltk.download("stopwords", quiet=True)
    except Exception:
        pass
    from nltk.corpus import stopwords as sw
    _STOPWORDS = set(sw.words("english")) if hasattr(sw, "words") else set()

# --- Tiny utility: text -> tf-idf-ish vector (very simplified) ---
def _tokenize(text: str) -> List[str]:
    try:
        return [t.lower() for t in word_tokenize(text) if t.isalnum() and t.lower() not in _STOPWORDS]
    except Exception:
        return [t for t in text.lower().split() if t.isalnum() and t not in _STOPWORDS]

def _tf(tokens: List[str]) -> Dict[str, float]:
    d = {}
    for t in tokens:
        d[t] = d.get(t, 0) + 1.0
    l = len(tokens) or 1.0
    return {k: v / l for k, v in d.items()}

def _cos(a: Dict[str, float], b: Dict[str, float]) -> float:
    keys = set(a) | set(b)
    dot = sum(a.get(k, 0.0) * b.get(k, 0.0) for k in keys)
    na = math.sqrt(sum(v*v for v in a.values()))
    nb = math.sqrt(sum(v*v for v in b.values()))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)

_FAQ_VECS = []
for item in _FAQ_DATA.get("faqs", []):
    _FAQ_VECS.append((_tf(_tokenize(item["q"])), item["a"]))

def try_faq(question: str) -> Tuple[bool, str, float]:
    """Return (matched, answer, score)."""
    qvec = _tf(_tokenize(question))
    best_score, best_ans = 0.0, None
    for vec, ans in _FAQ_VECS:
        s = _cos(qvec, vec)
        if s > best_score:
            best_score, best_ans = s, ans
    if best_score >= FAQ_THRESHOLD and best_ans:
        return True, best_ans, best_score
    return False, "", best_score

# --- Transformer chatbot (DialoGPT-small) ---
# Cached globally so it's loaded once per process
_tokenizer = None
_model = None
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def _load_model():
    global _tokenizer, _model
    if _tokenizer is None or _model is None:
        name = "microsoft/DialoGPT-small"
        _tokenizer = AutoTokenizer.from_pretrained(name)
        _model = AutoModelForCausalLM.from_pretrained(name).to(_device)
    return _tokenizer, _model

def generate_reply(history: List[Tuple[str, str]], user_msg: str, max_new_tokens: int = 120) -> Dict:
    """history: list of (user, bot) strings for the last N turns."""
    # Try FAQ first
    matched, faq_ans, score = try_faq(user_msg)
    if matched:
        return {
            "text": faq_ans,
            "meta": {"source": "faq", "score": round(score, 3)}
        }

    # Otherwise, use DialoGPT with a simple concatenated context
    tok, mdl = _load_model()
    # Build context: alternating lines with special separators
    context_lines = []
    for u, b in history[-(MAX_TURNS_CONTEXT//2):]:
        if u:
            context_lines.append(f"User: {u}")
        if b:
            context_lines.append(f"Bot: {b}")
    context_lines.append(f"User: {user_msg}")
    context = "\n".join(context_lines) + "\nBot:"

    inputs = tok.encode(context, return_tensors="pt").to(_device)
    outputs = mdl.generate(
        inputs,
        max_new_tokens=max_new_tokens,
        pad_token_id=tok.eos_token_id,
        do_sample=True,
        top_k=40,
        top_p=0.92,
        temperature=0.8,
        eos_token_id=tok.eos_token_id,
    )
    gen_text = tok.decode(outputs[0], skip_special_tokens=True)
    # Extract the tail after the last "Bot:"
    reply = gen_text.split("Bot:")[-1].strip()
    return {
        "text": reply if reply else "I'm here to help! Could you rephrase that?",
        "meta": {"source": "model", "score": round(score, 3)}
    }
