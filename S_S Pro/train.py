import os, json, joblib
import numpy as np
from glob import glob
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold

SAMPLES_DIR = "samples"
MODEL_PATH = "model.joblib"
META_PATH = "meta.json"

def load_data():
    X, y = [], []
    for f in glob(os.path.join(SAMPLES_DIR, "*.npy")):
        base = os.path.basename(f)
        label = base.split("_")[0]
        feat = np.load(f)
        if feat.ndim == 1:
            X.append(feat)
            y.append(label)
    X = np.array(X, dtype=np.float32)
    y = np.array(y)
    return X, y

def main():
    X, y = load_data()
    if len(X) == 0:
        print("No samples found. Please run collect.py first.")
        return

    print(f"Loaded {len(X)} samples, feature dim = {X.shape[1]}.")

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", probability=True, C=5.0, gamma="scale"))
    ])

    cv = StratifiedKFold(n_splits=min(5, len(np.unique(y))), shuffle=True, random_state=42)
    scores = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
    print(f"Cross-val accuracy: mean={scores.mean():.3f} ± {scores.std():.3f}")

    pipe.fit(X, y)
    joblib.dump(pipe, MODEL_PATH)
    with open(META_PATH, "w") as f:
        json.dump({
            "classes": sorted(list(set(y.tolist()))),
            "num_samples": int(len(X)),
            "feature_dim": int(X.shape[1])
        }, f, indent=2)

    print(f"Saved model to {MODEL_PATH} and metadata to {META_PATH}.")

if __name__ == "__main__":
    main()