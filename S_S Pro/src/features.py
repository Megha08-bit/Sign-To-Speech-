import numpy as np
import mediapipe as mp
import cv2

# MediaPipe hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def _hand_rect_size(landmarks):
    # rough 'scale' as max distance from wrist to others
    wrist = np.array([landmarks[0].x, landmarks[0].y, landmarks[0].z], dtype=np.float32)
    pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
    dists = np.linalg.norm(pts - wrist, axis=1)
    s = np.max(dists) + 1e-6
    return s

def extract_features_from_frame(image_bgr, hands):
    """Return fixed-length feature vector (shape: 126) for up to two hands.

    Vector layout:
    [left_hand(21*3) , right_hand(21*3)] with wrist-centered & scale-normalized coords.
    Empty hand => zeros.
    """
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)

    feat_left = np.zeros((21, 3), dtype=np.float32)
    feat_right = np.zeros((21, 3), dtype=np.float32)

    if results.multi_hand_landmarks and results.multi_handedness:
        # sort by handedness label
        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            label = handedness.classification[0].label.lower()  # 'left' or 'right'
            lm = hand_landmarks.landmark
            scale = _hand_rect_size(lm)
            center = np.array([lm[0].x, lm[0].y, lm[0].z], dtype=np.float32)  # wrist
            coords = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)
            coords = (coords - center) / scale  # normalize
            if label == 'left':
                feat_left = coords
            else:
                feat_right = coords

    # flatten to 126 dims (2 * 21 * 3)
    feat = np.concatenate([feat_left.flatten(), feat_right.flatten()]).astype(np.float32)
    return feat, results

def draw_hands(image_bgr, results):
    if results and results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                image_bgr, hand_landmarks, mp_hands.HAND_CONNECTIONS
            )

def make_hands(det_conf=0.6, track_conf=0.6):
    return mp_hands.Hands(
        static_image_mode=False, max_num_hands=2,
        min_detection_confidence=det_conf, min_tracking_confidence=track_conf
    )