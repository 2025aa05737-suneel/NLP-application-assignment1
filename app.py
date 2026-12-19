"""Flask backend (Layer 2): serves the web page and exposes the REST API.

    GET  /          -> web interface
    GET  /health    -> status of the backend and the T5 model
    POST /correct   -> {"text": "...", "mode": "t5_guarded"}  ->  JSON with per-sentence results

Run:  python app.py        (then open http://127.0.0.1:5000)
"""
import logging
import os

from flask import Flask, jsonify, render_template, request

from engine import MODES, T5_MODES, GrammarEngine
from t5_corrector import T5Unavailable
from text_utils import split_sentences

MAX_CHARS = 5000
MAX_SENTENCES = 60
DEFAULT_MODE = os.getenv("GEC_DEFAULT_MODE", "t5_guarded")

log = logging.getLogger("gec")


def create_app(engine: GrammarEngine = None) -> Flask:
    app = Flask(__name__)
    app.json.sort_keys = False
    engine = engine or GrammarEngine()

    @app.get("/")
    def index():
        return render_template("index.html", default_mode=DEFAULT_MODE, modes=MODES)

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "model": engine.t5.model_name,
                        "model_loaded": engine.t5.loaded, "modes": list(MODES)})

    @app.post("/correct")
    def correct():
        # ---- 1. receive and validate -------------------------------------------------
        if not request.is_json:
            return jsonify({"error": "Send the request as JSON (Content-Type: application/json)."}), 415
        data = request.get_json(silent=True)
        if not isinstance(data, dict) or not isinstance(data.get("text"), str):
            return jsonify({"error": "The JSON body must be an object with a string field 'text'."}), 400
        text = data["text"].strip()
        if not text:
            return jsonify({"error": "The text is empty. Enter at least one sentence."}), 400
        if len(text) > MAX_CHARS:
            return jsonify({"error": f"The text is too long ({len(text)} characters). Limit: {MAX_CHARS}."}), 413
        mode = data.get("mode") or DEFAULT_MODE
        if mode not in MODES:
            return jsonify({"error": f"Unknown mode '{mode}'. Use one of: {', '.join(MODES)}."}), 400

        if len(split_sentences(text)) > MAX_SENTENCES:
            return jsonify({"error": f"Too many sentences. Limit: {MAX_SENTENCES}."}), 413

        # ---- 2-6. split, detect, classify, correct --------------------------------------
        try:
            payload = engine.correct_text(text, mode)
        except T5Unavailable as exc:
            log.warning("T5 unavailable: %s", exc)
            return jsonify({"error": f"The correction model is not available: {exc}. "
                                     f"You can still use mode 'rules'."}), 503
        except Exception:  # pragma: no cover - unexpected
            log.exception("Correction failed")
            return jsonify({"error": "Unexpected error while correcting the text."}), 500

        return jsonify(payload)

    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    engine = GrammarEngine()
    if DEFAULT_MODE in T5_MODES and os.getenv("GEC_PRELOAD", "1") == "1":
        try:
            print(f"Loading model {engine.t5.model_name} (first run downloads ~900 MB)...")
            engine.warmup()
            print("Model ready.")
        except T5Unavailable as exc:
            print(f"WARNING: {exc}\nThe app will start, but only mode 'rules' will work.")
    create_app(engine).run(host="127.0.0.1", port=int(os.getenv("PORT", "5000")), debug=False)
