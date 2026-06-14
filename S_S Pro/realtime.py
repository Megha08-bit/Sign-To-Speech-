# realtime.py
import os, sys, time, cv2, joblib
import numpy as np
import config

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from src.features import make_hands, extract_features_from_frame, draw_hands
from src.smoothing import PredBuffer
from src.tts import Speaker


def main():
    # Load trained model
    try:
        model = joblib.load("model.joblib")
    except Exception:
        print("ERROR: model.joblib not found. Run train.py first.")
        return

    # Open camera
    cap = cv2.VideoCapture(config.VIDEO_INDEX)
    if not cap.isOpened():
        print("ERROR: Could not open camera.")
        return

    hands = make_hands(config.MP_DETECT_CONF, config.MP_TRACK_CONF)
    buf = PredBuffer(maxlen=config.PRED_BUFFER_LEN)

    # Create TTS speaker
    try:
        speaker = Speaker(rate=config.VOICE_RATE, volume=config.VOICE_VOLUME)
    except Exception as e:
        print("TTS initialization failed:", e)
        return

    # Startup voice test
    try:
        speaker.speak_if_new("Sign to speech system started", min_interval=0.5)
    except:
        print("Warning: Could not play startup voice.")

    speaking_enabled = True
    last_spoken_label = None
    last_spoken_time = 0.0

    print("Press s = toggle speech | r = reset | q = quit")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # Extract hand landmarks
        feat, results = extract_features_from_frame(frame, hands)
        draw_hands(frame, results)

        # ---------- PREDICTION ----------
        probas = model.predict_proba([feat])[0]
        idx = int(np.argmax(probas))
        pred_label = str(model.classes_[idx])
        pred_label_clean = pred_label.replace("_", " ")
        pred_prob = float(probas[idx])

        # Push into smoothing buffer
        buf.push(pred_label)
        mode_label, mode_frac = buf.mode()   # label that appears most in buffer, and its fraction

        # Use the buffered label as the "stable" label
        if mode_label is not None:
            stable_label = mode_label or pred_label
            stable_label_clean = stable_label.replace("_", " ")
            stability = mode_frac
        else:
            stable_label = pred_label
            stable_label_clean = pred_label_clean
            stability = 0.0

        # ---------- HUD TEXT ----------
        cv2.putText(
            frame,
            f"Pred: {stable_label_clean} ({pred_prob:.2f})",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )
        cv2.putText(
            frame,
            f"Speech: {'ON' if speaking_enabled else 'OFF'} (s)",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            1
        )
        cv2.putText(
            frame,
            f"Stability: {stability:.2f}",
            (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 200, 200),
            1
        )

        cv2.imshow("Realtime Sign → Speech", frame)

       # ---------- SPEAK WHEN LABEL CHANGES ----------
        now = time.time()

        # We assume you already computed:
        # stable_label, stable_label_clean, pred_prob, stability

        if (
            speaking_enabled
            and pred_prob >= config.SPEAK_MIN_PROB
            and stability >= config.MIN_STABILITY
        ):
            # Only speak if this label is different from last spoken
            if stable_label != last_spoken_label:
                try:
                    print(
                        f"[SPEAK] {stable_label_clean} "
                        f"(prob={pred_prob:.2f}, stability={stability:.2f})"
                    )
                    # no need for time-based debounce, only label change
                    speaker.speak_if_new(
                        stable_label_clean,
                        min_interval=0.0,   # we handle debouncing by label
                        interrupt=True
                    )
                except Exception as e:
                    print("TTS error:", e)

                last_spoken_label = stable_label
                buf.clear()
        # ================== END SPEECH BLOCK ==================

        # Keyboard control
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            speaking_enabled = not speaking_enabled
            print("Speech:", "ON" if speaking_enabled else "OFF")
        elif key == ord('r'):
            last_spoken_label = None
            print("Reset speech debouncing")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()