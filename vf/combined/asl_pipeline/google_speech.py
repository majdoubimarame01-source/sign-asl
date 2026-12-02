"""Streaming Google Cloud Speech-to-Text bridge for the local avatar demo."""

from __future__ import annotations

import base64
import binascii
import json
import logging
import os
import queue
import threading
from collections.abc import Callable
from typing import Any


SAMPLE_RATE_HZ = 16_000
MAX_AUDIO_MESSAGE_BYTES = 12_000


def _google_error_message(error: BaseException) -> str:
    """Return a useful setup hint without exposing credential contents."""
    name = type(error).__name__
    detail = str(error).splitlines()[0][:240]
    if name in {"DefaultCredentialsError", "RefreshError"}:
        return (
            "Identifiants Google Cloud introuvables ou invalides. Lance "
            "« gcloud auth application-default login », puis redémarre l’application."
        )
    if name in {"PermissionDenied", "Forbidden"} or "403" in detail:
        return (
            "Google refuse l’accès : vérifie que l’API Cloud Speech-to-Text est activée, "
            "que la facturation est active et que le compte ADC a l’autorisation de l’utiliser."
        )
    if name in {"Unauthenticated", "Unauthorized"} or "401" in detail:
        return "Google n’a pas accepté les identifiants. Relance « gcloud auth application-default login »."
    if "quota" in detail.casefold() or "429" in detail:
        return "Quota Google Speech-to-Text dépassé. Vérifie les quotas et la facturation du projet."
    return f"Erreur Google Speech-to-Text ({name}) : {detail or 'aucun détail fourni'}"


def stream_google_transcription(
    audio_queue: queue.Queue[bytes | None],
    emit: Callable[[dict[str, Any]], None],
    language_code: str = "en-US",
) -> None:
    """Send 16 kHz mono LINEAR16 audio to Google and emit interim/final text."""
    try:
        import google.auth
        from google.auth.exceptions import DefaultCredentialsError
        from google.cloud import speech
    except ImportError as error:
        emit({
            "type": "error",
            "message": "Dépendances Google absentes. Installe requirements.txt dans l’environnement du projet.",
        })
        return

    try:
        requested_project = os.environ.get("GOOGLE_CLOUD_PROJECT")
        credentials, detected_project = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"],
            quota_project_id=requested_project,
        )
        project = requested_project or detected_project
        if not project:
            emit({
                "type": "error",
                "message": "Projet Google Cloud introuvable. Définis GOOGLE_CLOUD_PROJECT avant de lancer l’application.",
            })
            return

        client = speech.SpeechClient(credentials=credentials)
        config = speech.RecognitionConfig(
            encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=SAMPLE_RATE_HZ,
            audio_channel_count=1,
            language_code=language_code,
            enable_automatic_punctuation=True,
            model="latest_long",
        )
        streaming_config = speech.StreamingRecognitionConfig(
            config=config,
            interim_results=True,
            single_utterance=False,
        )

        def requests():
            while True:
                chunk = audio_queue.get()
                if chunk is None:
                    return
                if chunk:
                    yield speech.StreamingRecognizeRequest(audio_content=chunk)

        emit({"type": "ready", "language": language_code, "project": project})
        responses = client.streaming_recognize(
            config=streaming_config,
            requests=requests(),
            timeout=3600,
        )
        for response in responses:
            for result in response.results:
                if not result.alternatives:
                    continue
                alternative = result.alternatives[0]
                emit({
                    "type": "final" if result.is_final else "interim",
                    "transcript": alternative.transcript.strip(),
                    "confidence": float(alternative.confidence),
                })
    except DefaultCredentialsError as error:
        emit({"type": "error", "message": _google_error_message(error)})
    except Exception as error:  # API/network errors are reported in the browser.
        emit({"type": "error", "message": _google_error_message(error)})


def start_google_speech_server(host: str, port: int):
    """Start a synchronous local WebSocket bridge; microphone audio stays in memory."""
    try:
        from websocket_server import WebsocketServer
    except ImportError as error:
        raise RuntimeError(
            "Le paquet « websocket-server » manque. Installe les dépendances de vf/combined/requirements.txt."
        ) from error

    try:
        server = WebsocketServer(host=host, port=port, loglevel=logging.ERROR)
    except OSError as error:
        raise RuntimeError(f"Impossible de démarrer le serveur vocal local sur le port {port} : {error}") from error

    sessions: dict[int, dict[str, Any]] = {}
    sessions_lock = threading.Lock()

    def send(client: dict[str, Any], state: dict[str, Any], payload: dict[str, Any]) -> None:
        if state["disconnected"].is_set():
            return
        message = json.dumps(payload, ensure_ascii=False)
        try:
            with state["send_lock"]:
                server.send_message(client, message)
        except Exception:
            state["disconnected"].set()

    def client_connected(client: dict[str, Any], _server) -> None:
        audio_queue: queue.Queue[bytes | None] = queue.Queue()
        state: dict[str, Any] = {
            "audio": audio_queue,
            "send_lock": threading.Lock(),
            "disconnected": threading.Event(),
            "stop_requested": threading.Event(),
        }
        with sessions_lock:
            sessions[client["id"]] = state

        def emit(payload: dict[str, Any]) -> None:
            send(client, state, payload)

        def run_recognizer() -> None:
            stream_google_transcription(
                audio_queue,
                emit,
                os.environ.get("ASL_STT_LANGUAGE", "en-US"),
            )
            if state["stop_requested"].is_set():
                send(client, state, {"type": "stopped"})

        send(client, state, {"type": "status", "message": "Connexion à Google Speech-to-Text…"})
        worker = threading.Thread(target=run_recognizer, name=f"google-speech-{client['id']}", daemon=True)
        state["worker"] = worker
        worker.start()

    def message_received(client: dict[str, Any], _server, message: str) -> None:
        with sessions_lock:
            state = sessions.get(client["id"])
        if state is None or state["disconnected"].is_set():
            return
        try:
            payload = json.loads(message)
        except (TypeError, json.JSONDecodeError):
            return
        if not isinstance(payload, dict):
            return
        if payload.get("type") == "stop":
            state["stop_requested"].set()
            state["audio"].put(None)
            return
        if payload.get("type") != "audio":
            return
        encoded = payload.get("data", "")
        if not isinstance(encoded, str) or len(encoded) > 4 * MAX_AUDIO_MESSAGE_BYTES // 3 + 8:
            send(client, state, {"type": "error", "message": "Bloc audio invalide ou trop volumineux."})
            state["audio"].put(None)
            return
        try:
            chunk = base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error):
            send(client, state, {"type": "error", "message": "Bloc audio mal encodé."})
            return
        if len(chunk) > MAX_AUDIO_MESSAGE_BYTES:
            send(client, state, {"type": "error", "message": "Bloc audio trop volumineux."})
            state["audio"].put(None)
            return
        state["audio"].put(chunk)

    def client_disconnected(client: dict[str, Any], _server) -> None:
        with sessions_lock:
            state = sessions.pop(client["id"], None)
        if state is not None:
            state["disconnected"].set()
            state["audio"].put(None)

    server.set_fn_new_client(client_connected)
    server.set_fn_message_received(message_received)
    server.set_fn_client_left(client_disconnected)
    try:
        thread = threading.Thread(target=server.serve_forever, name="google-speech-websocket", daemon=True)
        thread.start()
    except OSError as error:
        server.server_close()
        raise RuntimeError(f"Impossible de démarrer le serveur vocal local sur le port {port} : {error}") from error
    return server, thread
