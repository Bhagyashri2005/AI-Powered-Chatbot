let SESSION_ID = null;

async function newSession() {
  const res = await fetch('/api/new_session', { method: 'POST' });
  const data = await res.json();
  SESSION_ID = data.session_id;
  document.getElementById('sessionInfo').textContent = 'Session: ' + SESSION_ID.substring(0, 8);
}

function addBubble(text, who='bot', meta=null) {
  const chat = document.getElementById('chat');
  const wrap = document.createElement('div');
  wrap.className = 'bubble ' + (who === 'user' ? 'user' : 'bot');
  wrap.textContent = text;
  chat.appendChild(wrap);
  if (meta) {
    const m = document.createElement('div');
    m.className = 'meta';
    m.textContent = meta;
    chat.appendChild(m);
  }
  chat.scrollTop = chat.scrollHeight;
}

async function sendMessage() {
  const input = document.getElementById('input');
  const msg = input.value.trim();
  if (!msg) return;
  addBubble(msg, 'user');
  input.value = '';
  const res = await fetch('/api/message', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session_id: SESSION_ID, message: msg })
  });
  const data = await res.json();
  const meta = data.tokens?.source ? `[${data.tokens.source}${data.tokens.score!==undefined?': '+data.tokens.score:''}]` : null;
  addBubble(data.reply, 'bot', meta);
}

document.getElementById('send').addEventListener('click', sendMessage);
document.getElementById('input').addEventListener('keydown', (e)=>{
  if (e.key === 'Enter') sendMessage();
});

newSession();
