"""Servir le prototype local du personnage 3D haut du corps."""

from __future__ import annotations

import argparse
from collections import deque
import functools
import json
import pickle
import threading
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from asl_pipeline.google_speech import start_google_speech_server


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSETS_ROOT = PROJECT_ROOT / "assets"
DEMO_PAGE = ASSETS_ROOT / "three_upper_body" / "index.html"
DTW_REFERENCE_FILE = ASSETS_ROOT / "three_upper_body" / "dtw_reference_words.json"
MOTION_DIR = ASSETS_ROOT / "three_upper_body" / "motions"
DTW_LANDMARK_DIR = PROJECT_ROOT / "Sign-Language-Recognition--MediaPipe-DTW-master" / "data" / "dataset"


def load_dtw_references() -> dict[str, dict[str, str]]:
    """Lire les mots et les clips autorisés comme démonstrations de signes."""
    try:
        payload = json.loads(DTW_REFERENCE_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return {
        str(item["word"]).casefold(): {
            "word": str(item["word"]),
            "video_id": str(item["video_id"]),
        }
        for item in payload.get("references", [])
        if item.get("word") and item.get("video_id")
    }


DTW_REFERENCES = load_dtw_references()
DTW_WORDS = {key: value["word"] for key, value in DTW_REFERENCES.items()}
PREDICTION_EVENTS: deque[dict[str, object]] = deque(maxlen=100)
PREDICTION_LOCK = threading.Lock()
PREDICTION_COUNTER = 0
SPEECH_WEBSOCKET_PORT = 8766


@functools.lru_cache(maxsize=32)
def load_dtw_motion(word: str) -> dict[str, object] | None:
    """Charger les repères MediaPipe extraits d'une vidéo de classe, sinon le pickle DTW."""
    extracted = MOTION_DIR / f"{word.casefold()}.json"
    if extracted.is_file():
        try:
            payload = json.loads(extracted.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = None
        if isinstance(payload, dict) and payload.get("frames"):
            return payload

    reference = DTW_REFERENCES.get(word.casefold())
    if reference is None:
        return None

    video_id = reference["video_id"]
    clip_dir = DTW_LANDMARK_DIR / reference["word"] / video_id
    try:
        sequences = {
            name: pickle.loads((clip_dir / f"{prefix}_{video_id}.pickle").read_bytes())
            for name, prefix in (("pose", "pose"), ("left_hand", "lh"), ("right_hand", "rh"))
        }
    except (OSError, pickle.PickleError, EOFError, ValueError, AttributeError, ImportError):
        return None

    if not any(sequences.values()):
        return None
    frame_count = max(len(sequence) for sequence in sequences.values())
    dimensions = {"pose": 99, "left_hand": 63, "right_hand": 63}
    frames = []
    for index in range(frame_count):
        frame = {}
        for name, sequence in sequences.items():
            values = sequence[index] if index < len(sequence) else [0.0] * dimensions[name]
            frame[name] = [float(value) for value in values]
        frames.append(frame)

    return {"word": reference["word"], "video_id": video_id, "frames": frames}


class QuietStaticHandler(SimpleHTTPRequestHandler):
    """Servir les ressources locales sans journal HTTP verbeux."""

    def _send_json(self, status: int, payload: dict[str, object]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlsplit(self.path)
        if parsed.path == "/api/config":
            self._send_json(200, {"speech_websocket_port": SPEECH_WEBSOCKET_PORT})
            return
        if parsed.path.startswith("/api/sign-motion/"):
            self._send_sign_motion(unquote(parsed.path.rsplit("/", 1)[-1]))
            return
        if parsed.path != "/api/recognized-word":
            super().do_GET()
            return

        query = parse_qs(parsed.query)
        with PREDICTION_LOCK:
            cursor = PREDICTION_COUNTER
            if "after" not in query:
                events = []
            else:
                try:
                    after = int(query["after"][0])
                except (ValueError, IndexError):
                    self._send_json(400, {"error": "Le curseur after doit être un entier."})
                    return
                events = [event for event in PREDICTION_EVENTS if int(event["id"]) > after]
        self._send_json(200, {"cursor": cursor, "events": events})

    def _send_sign_motion(self, requested_word: str) -> None:
        payload = load_dtw_motion(requested_word)
        if payload is None:
            self._send_json(404, {"error": "Repères du signe introuvables."})
            return
        self._send_json(200, payload)

    def do_POST(self) -> None:
        global PREDICTION_COUNTER
        if urlsplit(self.path).path != "/api/recognized-word":
            self.send_error(404)
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "Longueur de requête invalide."})
            return
        if content_length <= 0 or content_length > 2048:
            self._send_json(413, {"error": "Taille de requête invalide."})
            return

        try:
            request = json.loads(self.rfile.read(content_length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(400, {"error": "Corps JSON invalide."})
            return

        raw_word = request.get("word") if isinstance(request, dict) else None
        canonical_word = DTW_WORDS.get(str(raw_word).strip().casefold()) if raw_word else None
        if canonical_word is None:
            self._send_json(400, {"error": "Mot absent du vocabulaire DTW configuré."})
            return

        with PREDICTION_LOCK:
            PREDICTION_COUNTER += 1
            event = {"id": PREDICTION_COUNTER, "word": canonical_word}
            PREDICTION_EVENTS.append(event)
        self._send_json(201, event)

    def end_headers(self) -> None:
        """Éviter qu'une ancienne version JavaScript reste en cache dans le navigateur."""
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        super().end_headers()

    def log_message(self, _format: str, *args: object) -> None:
        return


def build_parser() -> argparse.ArgumentParser:
    """Définir les options du petit serveur de démonstration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1",
                        help="interface locale du serveur")
    parser.add_argument("--port", type=int, default=8765,
                        help="port HTTP du prototype (défaut : 8765)")
    parser.add_argument("--speech-port", type=int, default=8766,
                        help="port WebSocket vocal local (défaut : 8766)")
    parser.add_argument("--no-browser", action="store_true",
                        help="imprimer l'URL sans ouvrir le navigateur")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Démarrer le serveur et ouvrir le prototype dans le navigateur."""
    global SPEECH_WEBSOCKET_PORT
    args = build_parser().parse_args(argv)
    if not DEMO_PAGE.is_file():
        raise SystemExit(f"Page du prototype introuvable : {DEMO_PAGE}")

    # Le serveur sert le dossier assets pour partager Three.js depuis SignFlow.
    handler = functools.partial(QuietStaticHandler, directory=str(ASSETS_ROOT))
    server = ThreadingHTTPServer((args.host, args.port), handler)
    server.daemon_threads = True
    SPEECH_WEBSOCKET_PORT = args.speech_port
    try:
        speech_server, speech_thread = start_google_speech_server(args.host, args.speech_port)
    except RuntimeError as error:
        server.server_close()
        raise SystemExit(str(error)) from error
    url = f"http://{args.host}:{server.server_address[1]}/three_upper_body/"
    print(f"Prototype du buste 3D : {url}", flush=True)
    print(f"Google Speech-to-Text (streaming) : ws://{args.host}:{args.speech_port}/speech", flush=True)
    print("Garde cette fenêtre ouverte; Ctrl+C arrête le serveur.", flush=True)

    if not args.no_browser:
        threading.Timer(0.35, webbrowser.open_new_tab, args=(url,)).start()

    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\nServeur du prototype arrêté.")
    finally:
        server.server_close()
        speech_server.shutdown()
        speech_server.server_close()
        speech_thread.join(timeout=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
