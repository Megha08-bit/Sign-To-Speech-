# Project configuration

# Camera index (try 0, 1, 2 if needed)
VIDEO_INDEX = 0

# Labels for signs (at least 30)
LABELS = [
    "hello", "yes", "no", "thank you", "please", "sorry","food","love you","Emergency","water",
    "ok","good luck","call","hospital"
]

# MediaPipe detection confidence
MP_DETECT_CONF = 0.6
MP_TRACK_CONF = 0.6

# Realtime smoothing buffer length (frames)
PRED_BUFFER_LEN = 7

# Minimum probability to accept prediction
MIN_PROB = 0.55

# Speech settings
SPEAK_MIN_PROB = 0.40 # we are NOT using it now ,but keep it simple
DEBOUNCE_SECS = 0.5  # min seconds between speaking different labels
VOICE_RATE = 220    # words per minute
VOICE_VOLUME = 1.0   # 0.0–1.0

#New:how stable the label must be in the buffer(0-1)
MIN_STABILITY=0.60  #at least 60% of recent frames same label