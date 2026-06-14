import os
import cv2
import numpy as np
from glob import glob
from src.features import make_hands, extract_features_from_frame, draw_hands
import config

SAVE_DIR = "samples"

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def next_index_for_label(label):
    pattern = os.path.join(SAVE_DIR, f"{label}_*.npy")
    files = glob(pattern)
    idxs = []
    for f in files:
        base = os.path.basename(f)
        try:
            idx = int(base.split("_")[-1].split(".")[0])
            idxs.append(idx)
        except:
            pass
    return (max(idxs) + 1) if idxs else 0

def delete_last_for_label(label):
    pattern = os.path.join(SAVE_DIR, f"{label}_*.npy")
    files = sorted(glob(pattern))
    if not files:
        return None
    last = files[-1]
    os.remove(last)
    return last

def counts_by_label():
    counts = {lbl:0 for lbl in config.LABELS}
    for f in glob(os.path.join(SAVE_DIR, "*.npy")):
        base = os.path.basename(f)
        lbl = base.split("_")[0]
        if lbl in counts:
            counts[lbl] += 1
    return counts

def draw_hud(frame, label_idx):
    h, w = frame.shape[:2]
    counts = counts_by_label()
    y = 20
    cv2.putText(frame, f"Label: [{label_idx+1}/{len(config.LABELS)}] {config.LABELS[label_idx]}",
                (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2); y += 30
    cv2.putText(frame, "Controls: [ / ] switch label | c capture | d delete last | q quit",
                (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1); y += 25
    # show counts compactly
    line = ""
    for i, lbl in enumerate(config.LABELS):
        line += f"{lbl}:{counts.get(lbl,0)}  "
        if (i+1) % 4 == 0:
            cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160,220,160), 1); y+=20
            line = ""
    if line:
        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160,220,160), 1)

def main():
    ensure_dir(SAVE_DIR)
    cap = cv2.VideoCapture(config.VIDEO_INDEX)
    if not cap.isOpened():
        print("ERROR: Could not open camera. Try changing VIDEO_INDEX in config.py.")
        return

    hands = make_hands(config.MP_DETECT_CONF, config.MP_TRACK_CONF)

    label_idx = 0
    print("Press [ and ] to switch labels, c to capture, d to delete last, q to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera frame read failed.")
            break

        feat, results = extract_features_from_frame(frame, hands)
        draw_hands(frame, results)
        draw_hud(frame, label_idx)
        cv2.imshow("Collect Samples", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('['):
            label_idx = (label_idx - 1) % len(config.LABELS)
        elif key == ord(']'):
            label_idx = (label_idx + 1) % len(config.LABELS)
        elif key == ord('c'):
            label = config.LABELS[label_idx]
            idx = next_index_for_label(label)
            path = os.path.join(SAVE_DIR, f"{label}_{idx:03d}.npy")
            np.save(path, feat)
            print(f"Saved: {path}")
        elif key == ord('d'):
            label = config.LABELS[label_idx]
            removed = delete_last_for_label(label)
            print("Deleted:", removed)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()