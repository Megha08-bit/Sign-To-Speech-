import pyttsx3
import threading
import time

class Speaker:
    """
    Threaded offline speaker using pyttsx3.
    Works with speak_if_new(text, min_interval, interrupt=True/False).
    """

    def __init__(self, rate: int = 170, volume: float = 1.0):
        try:
            # Force Windows SAPI5 driver
            self.engine = pyttsx3.init(driverName="sapi5")
        except Exception as e:
            raise RuntimeError("pyttsx3 init failed: " + str(e))

        self.engine.setProperty("rate", rate)
        self.engine.setProperty("volume", volume)

        self.lock = threading.Lock()
        self._last_spoken = ("", 0.0)

    def speak_if_new(self, text: str, min_interval: float = 1.5, interrupt: bool = False):
        """
        Speak 'text' if it's different from the last text or if enough time passed.
        If interrupt=True, stop any current speech before speaking the new one.
        """
        now = time.time()
        last_text, last_time = self._last_spoken

        text = str(text).replace("_", " ")

        if text != last_text or (now - last_time) >= float(min_interval):
            self._last_spoken = (text, now)
            thread = threading.Thread(
                target=self._speak,
                args=(text, interrupt),
                daemon=True
            )
            thread.start()

    def _speak(self, text: str, interrupt: bool):
        with self.lock:
            try:
                if interrupt:
                    # stop whatever is currently being spoken
                    self.engine.stop()
                self.engine.say(text)
                self.engine.runAndWait()
            except Exception as e:
                print("TTS ERROR:", e)