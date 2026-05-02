"""
Flask Web Server for Real-Time Translator Pro.
REST API + Web UI + Admin Panel.
"""

import functools
import os
import sys
import secrets
from datetime import datetime, timedelta

from flask import (
    Flask, request, jsonify, render_template, redirect,
    url_for, session, flash, g
)

# Add parent directory to path for engine imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from engine import Translator, TTS, detect_language

from database import (
    init_db, create_user, authenticate, get_user_by_id, get_user_by_api_key,
    get_all_users, update_user_plan, toggle_user_active, regenerate_api_key,
    save_translation, get_user_usage, check_usage_limit, get_user_translations,
    get_all_plans, get_plan, get_user_glossary, add_glossary_entry, delete_glossary_entry,
    get_admin_stats
)

# Persistent secret key (survives restarts)
_SECRET_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".secret_key")
def _get_secret_key():
    if os.path.exists(_SECRET_FILE):
        with open(_SECRET_FILE, "r") as f:
            return f.read().strip()
    key = secrets.token_hex(32)
    with open(_SECRET_FILE, "w") as f:
        f.write(key)
    return key

app = Flask(__name__)
app.secret_key = _get_secret_key()
app.permanent_session_lifetime = timedelta(days=7)


# ═══════════════════════════════════════
#  Auth Decorators
# ═══════════════════════════════════════

def login_required(f):
    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login_page"))
        g.user = get_user_by_id(session["user_id"])
        if not g.user or not g.user["is_active"]:
            session.clear()
            return redirect(url_for("login_page"))
        return f(*args, **kwargs)
    return wrapper


def admin_required(f):
    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login_page"))
        g.user = get_user_by_id(session["user_id"])
        if not g.user or not g.user["is_admin"] or not g.user["is_active"]:
            flash("Access denied", "error")
            return redirect(url_for("dashboard"))
        return f(*args, **kwargs)
    return wrapper


def api_auth(f):
    """Authenticate via API key in header."""
    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        api_key = request.headers.get("X-API-Key") or request.headers.get("Authorization", "").replace("Bearer ", "")
        if not api_key:
            return jsonify({"error": "API key required"}), 401
        user = get_user_by_api_key(api_key)
        if not user:
            return jsonify({"error": "Invalid API key"}), 401
        g.user = user
        return f(*args, **kwargs)
    return wrapper


# ═══════════════════════════════════════
#  Web Pages - Auth
# ═══════════════════════════════════════

@app.route("/")
def index():
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login_page"))


@app.route("/login", methods=["GET", "POST"])
def login_page():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        user = authenticate(username, password)
        if user:
            session.permanent = True
            session["user_id"] = user["id"]
            return redirect(url_for("dashboard"))
        flash("Invalid username or password", "error")
    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register_page():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        display_name = request.form.get("display_name", "").strip()

        if len(password) < 6:
            flash("Password must be at least 6 characters", "error")
            return render_template("register.html")
        elif len(username) < 3:
            flash("Username must be at least 3 characters", "error")
            return render_template("register.html")
        else:
            try:
                user = create_user(username, email, password, display_name)
                session.permanent = True
                session["user_id"] = user["id"]
                return redirect(url_for("dashboard"))
            except ValueError as e:
                flash(str(e), "error")
    return render_template("register.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login_page"))


# ═══════════════════════════════════════
#  Web Pages - Dashboard
# ═══════════════════════════════════════

@app.route("/dashboard")
@login_required
def dashboard():
    usage = get_user_usage(g.user["id"])
    plan = get_plan(g.user["plan_id"])
    return render_template("dashboard.html", user=g.user, usage=usage, plan=plan)


@app.route("/translate")
@login_required
def translate_page():
    plan = get_plan(g.user["plan_id"])
    engines = plan["engines"].split(",") if plan else ["google"]
    return render_template("translate.html", user=g.user, languages=config.LANGUAGES,
                           lang_names=config.LANG_FULL_NAMES, engines=engines)


@app.route("/history")
@login_required
def history_page():
    query = request.args.get("q", "")
    try:
        page = max(1, int(request.args.get("page", 1)))
    except (ValueError, TypeError):
        page = 1
    limit = 20
    offset = (page - 1) * limit
    translations = get_user_translations(g.user["id"], query, limit, offset)
    return render_template("history.html", user=g.user, translations=translations,
                           query=query, page=page, languages=config.LANGUAGES)


@app.route("/profile")
@login_required
def profile_page():
    usage = get_user_usage(g.user["id"])
    plan = get_plan(g.user["plan_id"])
    plans = get_all_plans()
    glossary = get_user_glossary(g.user["id"])
    return render_template("profile.html", user=g.user, usage=usage, plan=plan,
                           plans=plans, glossary=glossary)


@app.route("/profile/regenerate-key", methods=["POST"])
@login_required
def regenerate_key():
    new_key = regenerate_api_key(g.user["id"])
    flash("API key regenerated", "success")
    return redirect(url_for("profile_page"))


@app.route("/glossary/add", methods=["POST"])
@login_required
def add_gloss():
    term = request.form.get("term", "").strip()
    translation = request.form.get("translation", "").strip()
    if term and translation:
        add_glossary_entry(g.user["id"], term, translation)
    return redirect(url_for("profile_page"))


@app.route("/glossary/delete/<int:entry_id>", methods=["POST"])
@login_required
def delete_gloss(entry_id):
    delete_glossary_entry(g.user["id"], entry_id)
    return redirect(url_for("profile_page"))


# ═══════════════════════════════════════
#  Web Pages - Admin
# ═══════════════════════════════════════

@app.route("/admin")
@admin_required
def admin_panel():
    stats = get_admin_stats()
    users = get_all_users()
    plans = get_all_plans()
    return render_template("admin.html", user=g.user, stats=stats, users=users, plans=plans)


@app.route("/admin/user/<int:user_id>/plan", methods=["POST"])
@admin_required
def admin_change_plan(user_id):
    try:
        plan_id = int(request.form.get("plan_id", 1))
    except (ValueError, TypeError):
        plan_id = 1
    update_user_plan(user_id, plan_id)
    flash("Plan updated", "success")
    return redirect(url_for("admin_panel"))


@app.route("/admin/user/<int:user_id>/toggle", methods=["POST"])
@admin_required
def admin_toggle_user(user_id):
    if user_id != g.user["id"]:
        toggle_user_active(user_id)
        flash("User status toggled", "success")
    return redirect(url_for("admin_panel"))


# ═══════════════════════════════════════
#  REST API
# ═══════════════════════════════════════

@app.route("/api/translate", methods=["POST"])
@api_auth
def api_translate():
    """
    POST /api/translate
    Headers: X-API-Key: trpro_...
    Body: {"text": "Hello", "source": "en", "target": "fa", "engine": "google"}
    """
    data = request.get_json()
    if not data or "text" not in data:
        return jsonify({"error": "Missing 'text' field"}), 400

    text = data["text"]
    source = data.get("source", "auto")
    target = data.get("target", "fa")
    engine = data.get("engine", "google")

    # Check plan limits
    allowed, msg = check_usage_limit(g.user["id"])
    if not allowed:
        return jsonify({"error": msg, "code": "limit_exceeded"}), 429

    # Check engine access
    plan = get_plan(g.user["plan_id"])
    allowed_engines = plan["engines"].split(",") if plan else ["google"]
    if engine not in allowed_engines:
        return jsonify({"error": f"Engine '{engine}' not available in your plan"}), 403

    # Auto-detect
    detected = None
    if source == "auto":
        detected = detect_language(text)
        source = detected

    # Translate
    Translator.set_engine(engine)
    result = Translator.translate(text, source, target)

    if result.startswith("[Translation Error"):
        return jsonify({"error": result}), 500

    # Save
    save_translation(g.user["id"], text, result, source, target, Translator.get_engine_name())

    return jsonify({
        "translation": result,
        "source_lang": source,
        "target_lang": target,
        "detected_lang": detected,
        "engine": Translator.get_engine_name(),
        "chars": len(text),
    })


@app.route("/api/detect", methods=["POST"])
@api_auth
def api_detect():
    """Detect language of text."""
    data = request.get_json()
    if not data or "text" not in data:
        return jsonify({"error": "Missing 'text'"}), 400
    lang = detect_language(data["text"])
    name = config.LANG_FULL_NAMES.get(lang, lang)
    return jsonify({"language": lang, "name": name})


@app.route("/api/languages", methods=["GET"])
def api_languages():
    """Get supported languages."""
    langs = []
    for code, (display, voice, gender) in config.LANGUAGES.items():
        langs.append({"code": code, "name": display, "full_name": config.LANG_FULL_NAMES.get(code, display)})
    return jsonify({"languages": langs})


@app.route("/api/usage", methods=["GET"])
@api_auth
def api_usage():
    """Get current usage stats."""
    usage = get_user_usage(g.user["id"])
    plan = get_plan(g.user["plan_id"])
    return jsonify({"usage": usage, "plan": dict(plan) if plan else None})


@app.route("/api/history", methods=["GET"])
@api_auth
def api_history():
    """Get translation history."""
    query = request.args.get("q", "")
    try:
        limit = min(int(request.args.get("limit", 20)), 100)
        offset = max(0, int(request.args.get("offset", 0)))
    except (ValueError, TypeError):
        limit, offset = 20, 0
    translations = get_user_translations(g.user["id"], query, limit, offset)
    return jsonify({"translations": translations})


# ═══════════════════════════════════════
#  AJAX endpoints (for web UI)
# ═══════════════════════════════════════

@app.route("/ajax/translate", methods=["POST"])
@login_required
def ajax_translate():
    data = request.get_json()
    text = data.get("text", "")
    source = data.get("source", "auto")
    target = data.get("target", "fa")
    engine = data.get("engine", "google")

    if not text.strip():
        return jsonify({"error": "Empty text"}), 400

    allowed, msg = check_usage_limit(g.user["id"])
    if not allowed:
        return jsonify({"error": msg}), 429

    detected = None
    if source == "auto":
        detected = detect_language(text)
        source = detected

    Translator.set_engine(engine)
    result = Translator.translate(text, source, target)

    if not result.startswith("[Translation Error"):
        save_translation(g.user["id"], text, result, source, target, Translator.get_engine_name())

    return jsonify({
        "translation": result,
        "detected_lang": detected,
        "engine": Translator.get_engine_name(),
    })


# ═══════════════════════════════════════
#  Run
# ═══════════════════════════════════════

if __name__ == "__main__":
    init_db()
    debug_mode = os.environ.get("FLASK_DEBUG", "0") == "1"
    print("=" * 50)
    print("  Real-Time Translator Pro - Web Server")
    print("  http://localhost:5000")
    if debug_mode:
        print("  DEBUG MODE ON")
    print("=" * 50)
    app.run(host="0.0.0.0", port=5000, debug=debug_mode)
