import joblib
import os
from glob import glob

folder = "samples"
counts = {}
for f in glob(folder + "/*.npy"):
    lbl = os.path.basename(f).split("_")[0]
    counts[lbl] = counts.get(lbl, 0) + 1

print(counts)
pipe = joblib.load("model.joblib")
print("Classes the model knows:", pipe.classes_)