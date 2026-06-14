from collections import deque, Counter

class PredBuffer:
    def __init__(self, maxlen=15):
        self.buf = deque(maxlen=maxlen)
    def push(self, label): self.buf.append(label)
    def mode(self):
        if not self.buf: return None, 0.0
        from collections import Counter
        label, c = Counter(self.buf).most_common(1)[0]
        return label, c / len(self.buf)
    def clear(self): self.buf.clear()