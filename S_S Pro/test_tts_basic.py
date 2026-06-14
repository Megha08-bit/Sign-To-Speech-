import pyttsx3

print("Initializing engine...")
engine = pyttsx3.init()
engine.setProperty("rate", 180)
engine.setProperty("volume", 1.0)

print("Speaking...")
engine.say("This is a test of text to speech from Python.")
engine.runAndWait()
print("Done.")