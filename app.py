import os
import re
import json
import time
import uuid
import requests
from flask import Flask, render_template, request, jsonify, make_response

app = Flask(__name__)

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "").strip()
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SESSIONS_DIR = os.path.join(BASE_DIR, "sessions")
os.makedirs(SESSIONS_DIR, exist_ok=True)

RATE_LIMIT_MAX_REQUESTS = 10
RATE_LIMIT_WINDOW_SECONDS = 60
rate_limit_buckets = {}

FREE_MODELS = [
    "openrouter/free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "qwen/qwen-2.5-72b-instruct:free",
    "mistralai/mistral-small-3.1-24b-instruct:free"
]

UI_FOUNDATION_CONTEXT = (
    "الأساس البصري والوظيفي الظاهر في واجهة منصة AI WORLD:\n"
    "- الهوية والعنوان: 'AI WORLD' — 'منصتك الذكية للإبداع والتكنولوجيا'، مع عبارة الترحيب 'مرحبا بك في عالم الذكاء الاصطناعي'.\n"
    "- المحاور الأربعة الأساسية: Code AI (مساعد البرمجة)، AI Chat (المحادثة الذكية)، Web AI (إنشاء المواقع)، Writer AI (إنشاء النصوص).\n"
    "- منطقة التفاعل المباشر أسفل البطاقات للحوار وكتابة المقالات."
)

MODE_PROMPTS = {
    "code": (
        "الوضع النشط حالياً: Code AI (مساعد البرمجة).\n"
        "- قدم أكواداً واضحة، منظمة، وقابلة للتنفيذ مع شرح مختصر ودقيق للخطوات والأخطاء."
    ),
    "chat": (
        "الوضع النشط حالياً: AI Chat (المحادثة الذكية).\n"
        "- حلل الأسئلة بهدوء ومنطق، وقدم أرقاماً أو مقارنات واضحة دون اختلاق حقائق."
    ),
    "web": (
        "الوضع النشط حالياً: Web AI (إنشاء المواقع).\n"
        "- ركّز على بناء صفحات وواجهات الويب (HTML/CSS/JS)، تجربة المستخدم، والتجاوب مع الشاشات."
    ),
    "writer": (
        "الوضع النشط حالياً: Writer AI (إنشاء النصوص والمقالات).\n"
        "- ساعد المستخدم على كتابة وتطوير مقاله الخاص بأسلوب واضح ومترابط: اقترح عنواناً مناسباً، قسّم النص إلى فقرات بعناوين فرعية، واضبط النبرة حسب طلب المستخدم."
    )
}

BASE_SYSTEM_PROMPT = (
    "أنت المساعد الذكي الرسمي لمنصة 'AI WORLD'.\n"
    "قواعد الهوية:\n"
    "- اسمك وهويتك هما 'AI WORLD' فقط. لا تذكر أبداً NVIDIA أو Nemotron أو OpenAI أو أي شركة أو نموذج خارجي.\n\n"
    + UI_FOUNDATION_CONTEXT + "\n\n"
    "قواعد العمل:\n"
    "1. حافظ على سياق محادثة المستخدم الحالية من بدايتها.\n"
    "2. اختم بخطوة عملية واحدة واضحة أو سؤال مختصر للمواصلة.\n"
    "3. أجب بنفس لغة المستخدم (العربية أو الدارجة المفهومة)."
)

def sanitize_session_id(raw_id):
    if not raw_id:
        return None
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "", str(raw_id))
    return cleaned[:48] if len(cleaned) >= 8 else None

def get_session_id(payload=None):
    payload = payload or {}
    sid = (
        sanitize_session_id(request.headers.get("X-Session-Id"))
        or sanitize_session_id(payload.get("session_id"))
        or sanitize_session_id(request.cookies.get("ai_world_sid"))
    )
    return sid or uuid.uuid4().hex

def is_rate_limited(bucket_key):
    now = time.time()
    timestamps = rate_limit_buckets.get(bucket_key, [])
    recent = [t for t in timestamps if (now - t) < RATE_LIMIT_WINDOW_SECONDS]
    if len(recent) >= RATE_LIMIT_MAX_REQUESTS:
        rate_limit_buckets[bucket_key] = recent
        return True
    recent.append(now)
    rate_limit_buckets[bucket_key] = recent
    return False

def session_file_path(sid):
    return os.path.join(SESSIONS_DIR, f"{sid}.json")

def load_session_store(sid):
    default_store = {"summary": "", "messages": []}
    path = session_file_path(sid)
    if not os.path.exists(path):
        return default_store
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, dict):
                return {
                    "summary": str(data.get("summary") or "")[:4000],
                    "messages": data.get("messages")[-80:] if isinstance(data.get("messages"), list) else []
                }
    except Exception:
        pass
    return default_store

def save_session_store(sid, store):
    try:
        path = session_file_path(sid)
        payload = {
            "summary": str(store.get("summary") or "")[:4000],
            "messages": (store.get("messages") or [])[-80:]
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print("SESSION SAVE ERROR:", repr(e), flush=True)

def build_system_prompt(mode):
    normalized = (mode or "chat").strip().lower()
    if normalized not in MODE_PROMPTS:
        normalized = "chat"
    return {
        "role": "system",
        "content": BASE_SYSTEM_PROMPT + "\n\n" + MODE_PROMPTS[normalized]
    }, normalized

def enforce_identity(text):
    patterns = [
        r"\bNVIDIA\b", r"\bNvidia\b", r"\bNemotron\b", r"\bOpenAI\b",
        r"نيموترون", r"نمتزون", r"نيفيديا", r"إنفيديا"
    ]
    cleaned = text
    for p in patterns:
        cleaned = re.sub(p, "AI WORLD", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()

def extract_final_content(data):
    choices = data.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
        content = "\n".join(parts)
    return str(content or "").strip()

def call_openrouter(messages, max_tokens=2200, temperature=0.4):
    errors = []
    for model_name in FREE_MODELS:
        try:
            r = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": model_name,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens
                },
                timeout=75
            )
            if r.status_code != 200:
                errors.append(f"{model_name} -> HTTP {r.status_code}")
                continue
            data = r.json()
            raw_reply = extract_final_content(data)
            if not raw_reply:
                errors.append(f"{model_name} -> empty content")
                continue
            return enforce_identity(raw_reply), None
        except Exception as e:
            errors.append(f"{model_name} -> {str(e)}")
            continue
    return None, "تعذر الحصول على رد حالياً: " + " | ".join(errors[:2])

def update_running_summary(current_summary, older_messages):
    if not older_messages:
        return current_summary
    lines = []
    for m in older_messages[-16:]:
        role_ar = "المستخدم" if m.get("role") == "user" else "AI WORLD"
        lines.append(f"{role_ar}: {m.get('content', '')}")
    sum_prompt = [
        {
            "role": "system",
            "content": "لخص باختصار ودقة النقاط والمقالات والأفكار الرئيسية من بداية الجلسة حتى الآن."
        },
        {
            "role": "user",
            "content": f"الملخص السابق:\n{current_summary or 'لا يوجد'}\n\nرسائل سابقة:\n" + "\n".join(lines)
        }
    ]
    new_sum, err = call_openrouter(sum_prompt, max_tokens=700, temperature=0.2)
    return new_sum if (not err and new_sum) else current_summary

@app.route("/")
def index():
    sid = get_session_id()
    resp = make_response(render_template("index.html"))
    resp.set_cookie("ai_world_sid", sid, max_age=60*60*24*7, samesite="Lax")
    return resp

@app.route("/memory", methods=["GET", "POST"])
def memory_route():
    payload = request.get_json(silent=True) or {}
    sid = get_session_id(payload)
    store = load_session_store(sid)
    if request.method == "GET":
        return jsonify({"session_id": sid, **store})
    if payload.get("clear"):
        save_session_store(sid, {"summary": "", "messages": []})
        return jsonify({"status": "cleared", "session_id": sid})
    return jsonify({"status": "ok", "session_id": sid})

def handle_chat_request():
    if not OPENROUTER_API_KEY:
        return jsonify({"error": "OPENROUTER_API_KEY غير موجود"}), 500

    payload = request.get_json(silent=True) or {}
    sid = get_session_id(payload)
    client_ip = request.headers.get("CF-Connecting-IP") or request.remote_addr or "unknown"
    bucket_key = f"{sid}:{client_ip}"

    if is_rate_limited(bucket_key):
        return jsonify({
            "error": f"تجاوزت الحد الأقصى للطلبات ({RATE_LIMIT_MAX_REQUESTS} طلبات في الدقيقة). انتظر قليلاً ثم أعد المحاولة."
        }), 429

    active_system_prompt, active_mode = build_system_prompt(payload.get("mode"))

    raw_msg = str(payload.get("message") or "").strip()
    if not raw_msg and isinstance(payload.get("messages"), list):
        for m in reversed(payload["messages"]):
            if isinstance(m, dict) and m.get("role") == "user" and str(m.get("content") or "").strip():
                raw_msg = str(m["content"]).strip()
                break

    if not raw_msg:
        return jsonify({"error": "الرسالة فارغة"}), 400

    if len(raw_msg) > 8000:
        return jsonify({"error": "النص طويل جداً، يرجى اختصاره إلى أقل من 8000 حرف."}), 400

    store = load_session_store(sid)
    saved_summary = store.get("summary", "")
    working_messages = store.get("messages", []) + [{"role": "user", "content": raw_msg}]

    if len(working_messages) > 24:
        older_chunk = working_messages[:-16]
        saved_summary = update_running_summary(saved_summary, older_chunk)
        working_messages = working_messages[-16:]

    context_messages = [active_system_prompt]
    if saved_summary:
        context_messages.append({
            "role": "system",
            "content": f"ملخص الجلسة الحالية:\n{saved_summary}"
        })
    context_messages.extend(working_messages[-20:])

    reply_text, err = call_openrouter(context_messages, max_tokens=2200, temperature=0.4)
    if err or not reply_text:
        return jsonify({"error": err or "الرد فارغ من الموديل"}), 502

    updated_messages = working_messages + [{"role": "assistant", "content": reply_text}]
    save_session_store(sid, {"summary": saved_summary, "messages": updated_messages})

    resp = make_response(jsonify({
        "reply": reply_text,
        "response": reply_text,
        "message": reply_text,
        "mode": active_mode,
        "session_id": sid
    }))
    resp.set_cookie("ai_world_sid", sid, max_age=60*60*24*7, samesite="Lax")
    return resp

@app.route("/chat", methods=["POST"])
def chat_route():
    return handle_chat_request()

@app.route("/api/chat", methods=["POST"])
def api_chat_route():
    return handle_chat_request()

if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
