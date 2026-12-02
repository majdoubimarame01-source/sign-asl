"""Lecture locale et asynchrone du texte épelé."""

from __future__ import annotations

import importlib.util
import queue
import threading


class SpeechAssistant:
    """Lire le texte demandé sans bloquer la boucle d'images de la webcam.

    Le moteur ``pyttsx3`` utilise la voix par défaut du système et ne nécessite pas
    de service en ligne. Une seule phrase en attente est conservée : une nouvelle
    demande remplace l'ancienne si la voix est déjà occupée.
    """

    def __init__(self, rate: int = 165) -> None:
        self.rate = rate
        self._queue: queue.Queue[str | None] = queue.Queue(maxsize=1)
        self._error: str | None = None
        self._thread: threading.Thread | None = None
        self.available = importlib.util.find_spec("pyttsx3") is not None

        if self.available:
            self._thread = threading.Thread(
                target=self._worker,
                name="asl-speech-assistant",
                daemon=True,
            )
            self._thread.start()

    def speak(self, text: str) -> tuple[bool, str]:
        """Mettre une phrase en file de lecture, ou retourner une explication."""
        phrase = " ".join(text.split())
        if not phrase:
            return False, "Aucun texte a lire"
        if not self.available:
            return False, "Voix indisponible : installez pyttsx3"
        if self._error:
            return False, f"Erreur de synthese vocale : {self._error}"

        # Garder uniquement la demande la plus récente si la voix est occupée.
        try:
            self._queue.put_nowait(phrase)
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(phrase)
            except queue.Full:
                return False, "La voix est occupee; reessayez"
        return True, "Lecture vocale demandee"

    def close(self) -> None:
        """Demander l'arrêt du worker à la fermeture de la démo."""
        if self._thread is None:
            return
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass
        self._thread.join(timeout=0.5)

    def _worker(self) -> None:
        """Initialiser SAPI dans son thread, puis lire les phrases reçues."""
        try:
            import pyttsx3

            engine = pyttsx3.init()
            engine.setProperty("rate", self.rate)
        except Exception as error:  # une voix système peut être absente ou mal configurée
            self._error = str(error)
            self.available = False
            return

        while True:
            phrase = self._queue.get()
            if phrase is None:
                break
            try:
                engine.say(phrase)
                engine.runAndWait()
            except Exception as error:  # ne pas faire planter l'interface webcam
                self._error = str(error)
                self.available = False
                break
        try:
            engine.stop()
        except Exception:
            pass
