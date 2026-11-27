from __future__ import annotations

import os

_CPU_LOGICAL = os.cpu_count() or 4
_NUM_THREADS = max(1, min(4, _CPU_LOGICAL))
os.environ.setdefault("OMP_NUM_THREADS", str(_NUM_THREADS))
os.environ.setdefault("MKL_NUM_THREADS", str(_NUM_THREADS))
os.environ.setdefault("OPENBLAS_NUM_THREADS", str(_NUM_THREADS))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import pickle
import re
import logging
import shutil
import time as _time
import threading
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import torch

torch.set_num_threads(_NUM_THREADS)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from transformers import (
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)
from flask import (
    Flask, render_template, request, jsonify, session,
    redirect, url_for, flash,
)
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash

BASE_DIR = Path(__file__).resolve().parent
EMOTION_DIR = BASE_DIR / "models" / "emotion_model"
GENERATOR_DIR = BASE_DIR / "models" / "response_generator"
EMBEDDER_DIR = BASE_DIR / "models" / "helper_models" / "all-MiniLM-L6-v2"
TRANSLATOR_DIR = BASE_DIR / "models" / "roman-urdu-translator"
LABELS_PATH = BASE_DIR / "assets" / "label_encoder.pkl"
RAG_INDEX_PATH = BASE_DIR / "assets" / "rag" / "grounding.index"
RAG_PAIRS_PATH = BASE_DIR / "assets" / "rag" / "grounding_pairs.pkl"

_TRANSLATOR_IMPORT_PATH = str(TRANSLATOR_DIR)
if _TRANSLATOR_IMPORT_PATH not in __import__("sys").path:
    __import__("sys").path.insert(0, _TRANSLATOR_IMPORT_PATH)

from translate import translate as roman_translate
from translate import load_for_inference as load_translator_for_inference
from config import get_config as get_translator_config

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")
log = logging.getLogger("app")
log.info("CPU threads: %d (logical cores: %d)", _NUM_THREADS, _CPU_LOGICAL)

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "change-me-in-production-please-12345")
app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{BASE_DIR / 'database.db'}"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
db = SQLAlchemy(app)


def _utcnow_naive() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class User(db.Model):
    __tablename__ = "users"
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False, index=True)
    email = db.Column(db.String(160), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    created_at = db.Column(db.DateTime, default=_utcnow_naive)
    chats = db.relationship("Chat", backref="user", cascade="all, delete-orphan", lazy=True)


class Chat(db.Model):
    __tablename__ = "chats"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    title = db.Column(db.String(140), default="New conversation")
    created_at = db.Column(db.DateTime, default=_utcnow_naive)
    updated_at = db.Column(db.DateTime, default=_utcnow_naive)
    messages = db.relationship(
        "Message",
        backref="chat",
        cascade="all, delete-orphan",
        order_by="Message.id",
        lazy=True,
    )


class Message(db.Model):
    __tablename__ = "messages"
    id = db.Column(db.Integer, primary_key=True)
    chat_id = db.Column(db.Integer, db.ForeignKey("chats.id"), nullable=False, index=True)
    role = db.Column(db.String(16), nullable=False)
    content = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=_utcnow_naive)


with app.app_context():
    db.create_all()


class LocalMiniLM:
    def __init__(self, model_dir: Path, device: torch.device) -> None:
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_dir,
            local_files_only=True,
        )
        self.model = AutoModel.from_pretrained(
            model_dir,
            local_files_only=True,
        ).to(device).eval()

    def encode(self, texts: list[str], **_: Any) -> np.ndarray:
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}

        with torch.inference_mode():
            hidden = self.model(**encoded).last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            emb = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-9)
            emb = torch.nn.functional.normalize(emb, p=2, dim=1)

        return emb.cpu().numpy()


def _missing(paths: list[Path]) -> list[str]:
    return [str(p.relative_to(BASE_DIR)) for p in paths if not p.exists()]


STRATEGY_BY_EMOTION = {
    "sad": "comfort_and_validate",
    "lonely": "comfort_and_validate",
    "angry": "deescalate_and_listen",
    "anxious": "ground_and_reassure",
    "stressed": "ground_and_reassure",
    "happy": "celebrate_and_encourage",
    "neutral": "listen_and_support",
}

ANGLE_BY_STRATEGY = {
    "comfort_and_validate": "Validate the feeling in your own words, then gently invite them to share more.",
    "deescalate_and_listen": "Acknowledge the frustration without judgment, then ask what triggered it.",
    "ground_and_reassure": "Gently normalize the feeling and offer one small, concrete grounding suggestion.",
    "celebrate_and_encourage": "Share genuine enthusiasm and ask a specific follow-up question.",
    "listen_and_support": "Ask an open, curious question about what they just shared.",
}


def _load_translator(translator_config: dict[str, Any], device: torch.device):
    current_dir = Path.cwd()
    try:
        os.chdir(TRANSLATOR_DIR)
        return load_translator_for_inference(translator_config, device)
    finally:
        os.chdir(current_dir)


def _ensure_generator_weights() -> None:
    weights_path = GENERATOR_DIR / "model.safetensors"
    if weights_path.exists():
        return

    weight_parts = sorted(GENERATOR_DIR.glob("model.safetensors.part-*"))
    if not weight_parts:
        raise FileNotFoundError(f"Missing generator weights: {weights_path}")

    temporary_path = weights_path.with_suffix(".safetensors.tmp")
    try:
        with temporary_path.open("wb") as output:
            for part_path in weight_parts:
                with part_path.open("rb") as part:
                    shutil.copyfileobj(part, output)
        temporary_path.replace(weights_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def load_resources() -> dict[str, Any]:
    required = [
        EMOTION_DIR,
        GENERATOR_DIR,
        EMBEDDER_DIR,
        TRANSLATOR_DIR,
        LABELS_PATH,
        RAG_INDEX_PATH,
        RAG_PAIRS_PATH,
    ]

    missing = _missing(required)

    if missing:
        raise FileNotFoundError(
            "Missing required local files/folders: " + ", ".join(missing)
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dtype = torch.float16 if device.type == "cuda" else torch.float32

    log.info("Loading models on %s", device.type.upper())

    try:
        emotion_tokenizer = AutoTokenizer.from_pretrained(
            EMOTION_DIR,
            local_files_only=True,
        )

        emotion_model = AutoModelForSequenceClassification.from_pretrained(
            EMOTION_DIR,
            local_files_only=True,
            torch_dtype=model_dtype,
            low_cpu_mem_usage=True,
        ).to(device).eval()

        log.info("Emotion classifier loaded.")
    except Exception as exc:
        emotion_tokenizer = None
        emotion_model = None
        log.warning("Emotion model failed: %s", exc)

    try:
        _ensure_generator_weights()
        generator_tokenizer = AutoTokenizer.from_pretrained(
            GENERATOR_DIR,
            local_files_only=True,
        )

        if generator_tokenizer.pad_token is None:
            generator_tokenizer.pad_token = generator_tokenizer.eos_token

        generator_model = AutoModelForCausalLM.from_pretrained(
            GENERATOR_DIR,
            local_files_only=True,
            torch_dtype=model_dtype,
            low_cpu_mem_usage=True,
        ).to(device).eval()

        generator_model.config.use_cache = True

        if getattr(generator_model, "generation_config", None) is not None:
            generator_model.generation_config.use_cache = True

        n_params = sum(
            p.numel() for p in generator_model.parameters()
        )

        log.info(
            "Response generator loaded (%.2fM params)",
            n_params / 1e6,
        )

        log.info(
            "  chat_template present: %s",
            bool(getattr(generator_tokenizer, "chat_template", None)),
        )

        log.info(
            "  pad_token_id: %s | eos_token_id: %s",
            generator_tokenizer.pad_token_id,
            generator_tokenizer.eos_token_id,
        )

    except Exception as exc:
        generator_tokenizer = None
        generator_model = None
        log.exception("Generator load FAILED: %s", exc)

    try:
        embedder = LocalMiniLM(
            EMBEDDER_DIR,
            device,
        )
        log.info("MiniLM embedder loaded.")
    except Exception as exc:
        embedder = None
        log.warning("Embedder failed: %s", exc)

    translator_config = get_translator_config()

    translator_model, translator_tokenizer = _load_translator(
        translator_config,
        device,
    )

    log.info("Roman Urdu translator loaded.")

    rag_index = faiss.read_index(str(RAG_INDEX_PATH))

    with RAG_PAIRS_PATH.open("rb") as f:
        rag_pairs = pickle.load(f)

    with LABELS_PATH.open("rb") as f:
        label_encoder = pickle.load(f)

    log.info("RAG index: %s entries", f"{rag_index.ntotal:,}")

    log.info("═══ All resources loaded ═══")

    return {
        "device": device,
        "emotion_tokenizer": emotion_tokenizer,
        "emotion_model": emotion_model,
        "generator_tokenizer": generator_tokenizer,
        "generator_model": generator_model,
        "embedder": embedder,
        "rag_index": rag_index,
        "rag_pairs": rag_pairs,
        "label_encoder": label_encoder,
        "translator_config": translator_config,
        "translator_model": translator_model,
        "translator_tokenizer": translator_tokenizer,
    }


_RESOURCES: dict[str, Any] | None = None
_RESOURCES_LOCK = threading.Lock()
_RESOURCES_READY = threading.Event()
_RESOURCES_ERROR: str | None = None


def _load_resources_background() -> None:
    global _RESOURCES, _RESOURCES_ERROR

    try:
        log.info("🔄 Background loading started...")

        res = load_resources()

        with _RESOURCES_LOCK:
            _RESOURCES = res

        log.info("✅ Background loading complete — models are ready.")

    except Exception as exc:
        _RESOURCES_ERROR = str(exc)
        log.exception("❌ Background loading FAILED: %s", exc)

    finally:
        _RESOURCES_READY.set()


def get_resources() -> dict[str, Any]:
    if _RESOURCES is not None:
        return _RESOURCES

    if not _RESOURCES_READY.is_set():
        log.info("⏳ Waiting for models to finish loading...")
        _RESOURCES_READY.wait(timeout=600)

    if _RESOURCES is None:
        raise RuntimeError(
            _RESOURCES_ERROR or "Model loading failed"
        )

    return _RESOURCES


log.info("🚀 Starting Flask — models will load in background...")

_bg_thread = threading.Thread(
    target=_load_resources_background,
    daemon=True,
)

_bg_thread.start()


# ═══════════════════════════════════════════════════════════════════
# TRANSLATION CACHE — ONLY SPEED CHANGE.
# Output is bit-for-bit IDENTICAL to before. Reason it makes things
# fast: every turn, the previous history messages were translated
# AGAIN from scratch. Same input -> same output, so caching them
# means each historical message is translated exactly ONCE in its
# lifetime, then hits cache forever after. Quality is untouched.
# ═══════════════════════════════════════════════════════════════════
_TRANSLATION_CACHE: dict[tuple[str, str], str] = {}
_TRANSLATION_CACHE_LOCK = threading.Lock()
_TRANSLATION_CACHE_MAX = 1024


def _translate_cached(
    text: str,
    to: str,
    resources: dict[str, Any],
) -> str:
    key = (to, text)

    with _TRANSLATION_CACHE_LOCK:
        hit = _TRANSLATION_CACHE.get(key)

    if hit is not None:
        return hit

    out = roman_translate(
        text,
        to=to,
        config=resources["translator_config"],
        model=resources["translator_model"],
        tokenizer=resources["translator_tokenizer"],
        device=resources["device"],
        verbose=False,
    )

    with _TRANSLATION_CACHE_LOCK:
        if len(_TRANSLATION_CACHE) >= _TRANSLATION_CACHE_MAX:
            _TRANSLATION_CACHE.clear()
        _TRANSLATION_CACHE[key] = out

    return out


def roman_urdu_to_english(
    text: str,
    resources: dict[str, Any],
) -> str:
    return _translate_cached(text, "en", resources)


def english_to_roman_urdu(
    text: str,
    resources: dict[str, Any],
) -> str:
    return _translate_cached(text, "ur", resources)


def predict_emotion(
    text: str,
    resources: dict[str, Any],
) -> tuple[str, float]:

    if resources["emotion_model"] is None:
        return "neutral", 0.0

    tokenizer = resources["emotion_tokenizer"]
    model = resources["emotion_model"]

    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=256,
    )

    encoded = {
        k: v.to(resources["device"])
        for k, v in encoded.items()
    }

    with torch.inference_mode():
        probabilities = torch.softmax(
            model(**encoded).logits,
            dim=-1,
        )[0]

    class_id = int(
        torch.argmax(probabilities).item()
    )

    confidence = float(
        probabilities[class_id].item()
    )

    encoder = resources["label_encoder"]

    try:
        label = str(
            encoder.inverse_transform([class_id])[0]
        )
    except Exception:
        label = str(
            model.config.id2label.get(
                class_id,
                f"class_{class_id}",
            )
        )

    return label, confidence


def _pair_value(
    pairs: Any,
    key: str,
    index: int,
) -> str:

    if isinstance(pairs, dict) and key in pairs:
        value = pairs[key][index]

    elif isinstance(pairs, (list, tuple)):
        item = pairs[index]
        value = (
            item.get(key, "")
            if isinstance(item, dict)
            else item
        )

    else:
        value = ""

    return str(value)


def retrieve_context(
    text: str,
    resources: dict[str, Any],
    top_k: int = 3,
) -> list[str]:

    if resources["embedder"] is None:
        return []

    vector = resources["embedder"].encode(
        [text],
        normalize_embeddings=True,
    )

    _, indices = resources["rag_index"].search(
        np.asarray(vector, dtype="float32"),
        top_k,
    )

    if isinstance(resources["rag_pairs"], dict):
        total = len(resources["rag_pairs"]["outputs"])
    else:
        total = len(resources["rag_pairs"])

    contexts = []

    for index in indices[0]:
        if 0 <= int(index) < total:
            output = _pair_value(
                resources["rag_pairs"],
                "outputs",
                int(index),
            )

            if output:
                contexts.append(output)

    return contexts


def generate_response(
    text: str,
    emotion: str,
    contexts: list[str],
    history: list[dict[str, str]],
    resources: dict[str, Any],
) -> str:

    if resources["generator_model"] is None:
        log.warning("Generator model is None — returning fallback")

        return (
            contexts[0]
            if contexts
            else "I hear that this is difficult. What feels most important for you right now?"
        )

    strategy = STRATEGY_BY_EMOTION.get(
        emotion,
        "listen_and_support",
    )

    angle = ANGLE_BY_STRATEGY[strategy]

    grounding = (
        "\n".join(
            f"- {c}"
            for c in contexts[:2]
        )
        or "No example is available."
    )

    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "You are a compassionate mental health support chatbot. "
                "Give general emotional support, never diagnose or prescribe. "
                "The user's detected emotion is "
                f"{emotion}. "
                f"Use the strategy '{strategy}': {angle} "
                "Respond directly to the user's exact message in 1 or 2 "
                "warm, natural sentences. "
                "Do not invent facts, make assumptions, repeat the "
                "instructions, or mention emotions as labels. "
                "These are only optional grounding examples; adapt them "
                "instead of copying unrelated details:\n"
                f"{grounding}"
            ),
        }
    ]

    for item in history[-6:]:
        if item["role"] in {"user", "assistant"}:
            messages.append(
                {
                    "role": item["role"],
                    "content": item["content"],
                }
            )

    messages.append(
        {
            "role": "user",
            "content": text,
        }
    )

    tokenizer = resources["generator_tokenizer"]
    model = resources["generator_model"]

    try:
        if getattr(tokenizer, "chat_template", None):

            log.info("  using chat_template path")

            chat_encoded = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
                truncation=True,
                max_length=768,
            )

            encoded = dict(chat_encoded)

            if "attention_mask" not in encoded:
                encoded["attention_mask"] = torch.ones_like(
                    encoded["input_ids"]
                )

        else:

            log.info("  using fallback prompt path")

            prompt = "\n".join(
                f"{item['role'].title()}: {item['content']}"
                for item in messages
            ) + "\nAssistant:"

            encoded = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=768,
            )

        encoded = {
            k: v.to(resources["device"])
            for k, v in encoded.items()
        }

        log.info(
            "  prompt tokens: %d",
            encoded["input_ids"].shape[1],
        )

        with torch.inference_mode():

            generated = model.generate(
                **encoded,
                max_new_tokens=48,
                num_beams=1,
                num_return_sequences=1,
                do_sample=False,
                repetition_penalty=1.2,
                no_repeat_ngram_size=3,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        prompt_length = encoded["input_ids"].shape[1]

        candidates = []

        for output in generated:

            candidate = tokenizer.decode(
                output[prompt_length:],
                skip_special_tokens=True,
            ).strip()

            candidate = (
                candidate
                .split("\nUser:")[0]
                .split("\nAssistant:")[0]
                .strip()
            )

            if candidate:
                candidates.append(candidate)

        if candidates:
            log.info(
                "  generated: '%s'",
                candidates[0][:100],
            )

            return candidates[0]

        log.warning(
            "  no candidates generated, using fallback"
        )

        return (
            "I hear that this is difficult. "
            "What feels most important for you right now?"
        )

    except Exception as exc:

        log.exception(
            "❌ generate_response FAILED: %s",
            exc,
        )

        return (
            contexts[0]
            if contexts
            else "I hear that this is difficult. "
                 "What feels most important for you right now?"
        )


CRISIS_PATTERN = re.compile(
    r"\b(kill myself|suicide|suicidal|end my life|self[- ]harm|hurt myself)\b",
    re.I,
)


def crisis_response() -> str:
    return (
        "I am really sorry you are carrying this right now. "
        "If you may act on these thoughts or are in immediate danger, "
        "please call your local emergency number now or go to the nearest "
        "emergency department. Contact someone you trust and stay with them. "
        "A qualified mental-health professional or local crisis service can "
        "support you right now."
    )


def login_required(f):
    @wraps(f)
    def wrapper(*a, **kw):

        if "user_id" not in session:

            if request.path.startswith("/api/"):
                return jsonify(
                    {
                        "success": False,
                        "error": "Unauthorized",
                    }
                ), 401

            return redirect(
                url_for("login")
            )

        return f(*a, **kw)

    return wrapper


def current_user() -> User | None:
    uid = session.get("user_id")
    return db.session.get(User, uid) if uid else None


def make_title(text: str) -> str:
    text = (
        text or ""
    ).strip().replace("\n", " ")

    if not text:
        return "New conversation"

    words = text.split()

    t = " ".join(words[:6])

    if len(words) > 6:
        t += "…"

    return t[:80]


@app.route("/")
def landing():
    return render_template("video.html")


@app.route("/lets-chat")
def lets_chat():

    if "user_id" in session:
        return redirect(url_for("index"))

    return redirect(url_for("login"))


@app.route("/sign", methods=["GET", "POST"])
def sign():

    if request.method == "POST":

        username = (
            request.form.get("username") or ""
        ).strip()

        email = (
            request.form.get("email") or ""
        ).strip().lower()

        password = (
            request.form.get("password") or ""
        )

        confirm = (
            request.form.get("confirm") or ""
        )

        errors = []

        if not username or len(username) < 3:
            errors.append(
                "Username must be at least 3 characters."
            )

        if not re.match(
            r"^[^@\s]+@[^@\s]+\.[^@\s]+$",
            email,
        ):
            errors.append(
                "Please enter a valid email address."
            )

        if len(password) < 6:
            errors.append(
                "Password must be at least 6 characters."
            )

        if password != confirm:
            errors.append(
                "Passwords do not match."
            )

        if User.query.filter_by(
            username=username
        ).first():
            errors.append(
                "That username is already taken."
            )

        if User.query.filter_by(
            email=email
        ).first():
            errors.append(
                "That email is already registered."
            )

        if errors:

            for e in errors:
                flash(e, "error")

            return render_template(
                "sign.html",
                username=username,
                email=email,
            )

        db.session.add(
            User(
                username=username,
                email=email,
                password_hash=generate_password_hash(
                    password
                ),
            )
        )

        db.session.commit()

        flash(
            "Account created. Please sign in.",
            "success",
        )

        return redirect(
            url_for("login")
        )

    return render_template("sign.html")


@app.route("/login", methods=["GET", "POST"])
def login():

    if "user_id" in session:
        return redirect(url_for("index"))

    if request.method == "POST":

        ident = (
            request.form.get("identifier") or ""
        ).strip()

        password = (
            request.form.get("password") or ""
        )

        user = User.query.filter(
            (User.username == ident)
            | (User.email == ident.lower())
        ).first()

        if (
            not user
            or not check_password_hash(
                user.password_hash,
                password,
            )
        ):

            flash(
                "Invalid credentials. Please try again.",
                "error",
            )

            return render_template(
                "login.html",
                identifier=ident,
            )

        session["user_id"] = user.id
        session["username"] = user.username

        return redirect(
            url_for("index")
        )

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("landing"))


@app.route("/index")
@login_required
def index():
    return render_template(
        "index.html",
        username=current_user().username,
    )


@app.route("/about")
def about():
    return render_template("about.html")


@app.get("/api/chats")
@login_required
def api_list_chats():

    chats = (
        Chat.query
        .filter_by(user_id=session["user_id"])
        .order_by(Chat.updated_at.desc())
        .all()
    )

    return jsonify(
        {
            "success": True,
            "chats": [
                {
                    "id": c.id,
                    "title": c.title,
                    "updated_at": (
                        c.updated_at.isoformat()
                        if c.updated_at
                        else None
                    ),
                }
                for c in chats
            ],
        }
    )


@app.post("/api/chats/new")
@login_required
def api_new_chat():

    chat = Chat(
        user_id=session["user_id"],
        title="New conversation",
    )

    db.session.add(chat)
    db.session.commit()

    return jsonify(
        {
            "success": True,
            "chat_id": chat.id,
            "title": chat.title,
        }
    )


@app.get("/api/chats/<int:chat_id>")
@login_required
def api_get_chat(chat_id: int):

    chat = Chat.query.filter_by(
        id=chat_id,
        user_id=session["user_id"],
    ).first()

    if not chat:
        return jsonify(
            {
                "success": False,
                "error": "Chat not found.",
            }
        ), 404

    return jsonify(
        {
            "success": True,
            "chat": {
                "id": chat.id,
                "title": chat.title,
                "messages": [
                    {
                        "role": m.role,
                        "content": m.content,
                    }
                    for m in chat.messages
                ],
            },
        }
    )


@app.delete("/api/chats/<int:chat_id>")
@login_required
def api_delete_chat(chat_id: int):

    chat = Chat.query.filter_by(
        id=chat_id,
        user_id=session["user_id"],
    ).first()

    if not chat:
        return jsonify(
            {
                "success": False,
                "error": "Chat not found.",
            }
        ), 404

    db.session.delete(chat)
    db.session.commit()

    return jsonify(
        {
            "success": True,
        }
    )


@app.post("/api/chat")
@login_required
def api_chat():

    data = request.get_json(
        silent=True
    ) or {}

    text = (
        data.get("message") or ""
    ).strip()

    chat_id = data.get("chat_id")

    if not text:
        return jsonify(
            {
                "success": False,
                "error": "Message cannot be empty.",
            }
        ), 400

    if _RESOURCES is None:

        if not _RESOURCES_READY.is_set():
            log.info(
                "Models still loading — waiting up to 300s..."
            )

            _RESOURCES_READY.wait(
                timeout=300
            )

        if _RESOURCES is None:
            return jsonify(
                {
                    "success": False,
                    "error": (
                        "Models are still loading. "
                        "Please wait a moment and try again."
                    ),
                }
            ), 503

    if chat_id:

        chat = Chat.query.filter_by(
            id=chat_id,
            user_id=session["user_id"],
        ).first()

        if not chat:
            return jsonify(
                {
                    "success": False,
                    "error": "Chat not found.",
                }
            ), 404

    else:

        chat = Chat(
            user_id=session["user_id"],
            title=make_title(text),
        )

        db.session.add(chat)
        db.session.commit()

    history = [
        {
            "role": m.role,
            "content": m.content,
        }
        for m in chat.messages
    ]

    db.session.add(
        Message(
            chat_id=chat.id,
            role="user",
            content=text,
        )
    )

    if chat.title in (
        None,
        "",
        "New conversation",
    ):
        chat.title = make_title(text)

    chat.updated_at = _utcnow_naive()

    db.session.commit()

    try:

        t0 = _time.perf_counter()

        res = get_resources()

        t = _time.perf_counter()

        english_text = roman_urdu_to_english(
            text,
            res,
        )

        log.info(
            "  Roman Urdu → English: %.2fs",
            _time.perf_counter() - t,
        )

        english_history = []

        for item in history[-6:]:

            if item["role"] not in {
                "user",
                "assistant",
            }:
                continue

            t = _time.perf_counter()

            translated_history = roman_urdu_to_english(
                item["content"],
                res,
            )

            log.info(
                "  history translation: %.2fs",
                _time.perf_counter() - t,
            )

            english_history.append(
                {
                    "role": item["role"],
                    "content": translated_history,
                }
            )

        if CRISIS_PATTERN.search(
            english_text
        ):

            response = crisis_response()
            emotion = "support needed"
            confidence = 1.0

        else:

            t = _time.perf_counter()

            emotion, confidence = predict_emotion(
                english_text,
                res,
            )

            log.info(
                "  emotion: %.2fs -> %s (%.2f)",
                _time.perf_counter() - t,
                emotion,
                confidence,
            )

            t = _time.perf_counter()

            contexts = retrieve_context(
                english_text,
                res,
            )

            log.info(
                "  retrieval: %.2fs (%d hits)",
                _time.perf_counter() - t,
                len(contexts),
            )

            t = _time.perf_counter()

            response = generate_response(
                english_text,
                emotion,
                contexts,
                english_history,
                res,
            )

            log.info(
                "  generation: %.2fs",
                _time.perf_counter() - t,
            )

        t = _time.perf_counter()

        response = english_to_roman_urdu(
            response,
            res,
        )

        log.info(
            "  English → Roman Urdu: %.2fs",
            _time.perf_counter() - t,
        )

        log.info(
            "TOTAL: %.2fs",
            _time.perf_counter() - t0,
        )

    except Exception as exc:

        log.exception(
            "❌ /api/chat FAILED: %s",
            exc,
        )

        return jsonify(
            {
                "success": False,
                "error": (
                    "The response could not be generated. "
                    "Please try again."
                ),
            }
        ), 500

    db.session.add(
        Message(
            chat_id=chat.id,
            role="assistant",
            content=response,
        )
    )

    chat.updated_at = _utcnow_naive()

    db.session.commit()

    return jsonify(
        {
            "success": True,
            "chat_id": chat.id,
            "title": chat.title,
            "response": response,
            "emotion": emotion,
            "confidence": confidence,
        }
    )


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
        threaded=True,
    )