import uuid
from datetime import datetime
from typing import Optional, List, Tuple

from fastapi import FastAPI, Depends, Query, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from db import Base, engine, get_db
from models import ChatSession, Message
from sqlalchemy.orm import Session

from nlp import generate_reply

app = FastAPI(title="AI-Powered Chatbot", version="1.0.0")

# Create tables
Base.metadata.create_all(bind=engine)

# Serve static UI
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/", include_in_schema=False)
def index():
    return FileResponse("static/index.html")

class NewSessionResp(BaseModel):
    session_id: str

@app.post("/api/new_session", response_model=NewSessionResp)
def new_session(db: Session = Depends(get_db)):
    sid = str(uuid.uuid4())
    s = ChatSession(id=sid)
    db.add(s)
    db.commit()
    return {"session_id": sid}

class MessageReq(BaseModel):
    session_id: str
    message: str
    metadata: Optional[dict] = None

class MessageResp(BaseModel):
    session_id: str
    reply: str
    tokens: dict

def _get_history(db: Session, session_id: str, limit: int = 6) -> List[Tuple[str, str]]:
    msgs = db.query(Message).filter(Message.session_id == session_id).order_by(Message.timestamp.asc()).all()
    # Return list of (user, bot) for the last 'limit' turns
    pairs = []
    current_user = None
    for m in msgs:
        if m.sender == "user":
            current_user = m.text
        elif m.sender == "bot":
            pairs.append((current_user, m.text))
            current_user = None
    # Edge: if last message is user with no bot yet, keep it as an incomplete turn
    if current_user:
        pairs.append((current_user, ""))
    return pairs[-limit:]

@app.post("/api/message", response_model=MessageResp)
def post_message(req: MessageReq, db: Session = Depends(get_db)):
    # Validate session
    sess = db.query(ChatSession).filter(ChatSession.id == req.session_id).first()
    if not sess:
        raise HTTPException(status_code=404, detail="Invalid session_id")

    # Persist user message
    um = Message(session_id=req.session_id, sender="user", text=req.message)
    db.add(um)
    db.commit()

    # Build history and generate reply
    history = _get_history(db, req.session_id, limit=6)
    # The last pair contains the current user msg already; make sure model sees context correctly
    # Convert pairs back to alternating (u, b)
    # history already contains (user, bot) tuples
    result = generate_reply(history[:-1], req.message)
    reply = result["text"]

    # Persist bot reply
    bm = Message(session_id=req.session_id, sender="bot", text=reply)
    db.add(bm)
    db.commit()

    return {"session_id": req.session_id, "reply": reply, "tokens": result.get("meta", {})}

@app.get("/api/history")
def get_history(session_id: str = Query(...), db: Session = Depends(get_db)):
    # Validate session
    sess = db.query(ChatSession).filter(ChatSession.id == session_id).first()
    if not sess:
        raise HTTPException(status_code=404, detail="Invalid session_id")

    msgs = db.query(Message).filter(Message.session_id == session_id).order_by(Message.timestamp.asc()).all()
    return [{"sender": m.sender, "text": m.text, "timestamp": m.timestamp.isoformat()} for m in msgs]
