from src.tts import Speaker
import time

print("Creating Speaker...")
sp = Speaker(rate=180, volume=1.0)

print("Saying first sentence...")
sp.speak_if_new("Sign to speech system speaker test one", min_interval=0.1)
time.sleep(3)

print("Saying second sentence...")
sp.speak_if_new("Now saying a second sentence from speaker class", min_interval=0.1)
time.sleep(3)

print("Done.")