"""
train_model.py
--------------
Generates a synthetic balanced dataset (simulating MFCC features of
real vs. AI voices), trains a Random Forest classifier, evaluates it,
and saves the model + scaler to model.pkl.

Run:
    pip install numpy scikit-learn joblib librosa soundfile
    python train_model.py
"""

import os
import numpy as np
import joblib
import logging
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

DATASET_DIR = os.path.join(os.path.dirname(__file__), "..", "dataset")
MODEL_PATH  = os.path.join(os.path.dirname(__file__), "model.pkl")
N_MFCC      = 40
SAMPLE_RATE = 16_000
RANDOM_SEED = 42

# ────────────────────────────────────────────────────────────
# 1. Feature extraction helpers
# ────────────────────────────────────────────────────────────

def extract_features_from_array(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Extract MFCC + delta + delta² statistics from a 1-D audio array."""
    try:
        import librosa
    except ImportError:
        raise ImportError("librosa is required: pip install librosa")

    # Resample if needed
    if sr != SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE)
        sr = SAMPLE_RATE

    # Minimum 1 s of audio
    if len(y) < sr:
        y = np.pad(y, (0, sr - len(y)))

    mfcc        = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    delta       = librosa.feature.delta(mfcc)
    delta2      = librosa.feature.delta(mfcc, order=2)

    features = []
    for mat in [mfcc, delta, delta2]:
        features.extend([mat.mean(axis=1), mat.std(axis=1)])

    # Spectral features
    spec_centroid  = librosa.feature.spectral_centroid(y=y, sr=sr)
    spec_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    spec_rolloff   = librosa.feature.spectral_rolloff(y=y, sr=sr)
    zcr            = librosa.feature.zero_crossing_rate(y)

    for feat in [spec_centroid, spec_bandwidth, spec_rolloff, zcr]:
        features.append([feat.mean(), feat.std()])

    return np.concatenate(features)


def extract_features_from_file(path: str) -> np.ndarray | None:
    try:
        import librosa
        y, sr = librosa.load(path, sr=None, mono=True)
        return extract_features_from_array(y, sr)
    except Exception as e:
        log.warning(f"Could not process {path}: {e}")
        return None


# ────────────────────────────────────────────────────────────
# 2. Synthetic dataset (used when real audio files are absent)
# ────────────────────────────────────────────────────────────

def _make_synthetic_voice(is_fake: bool, rng: np.random.Generator) -> np.ndarray:
    """
    Simulate MFCC-based feature vector differences between real and AI voices.

    Real voices:
      - Higher spectral variation (MFCC std dev)
      - More natural pitch variation (delta MFCCs)
      - Slightly lower zero-crossing rate consistency

    AI voices:
      - More uniform MFCCs (lower std dev)
      - Smoother pitch trajectory (lower delta MFCC std dev)
      - Higher spectral centroid (synthetic brightness)
    """
    sr = SAMPLE_RATE
    dur = rng.integers(2, 5)          # 2–4 s
    t   = np.linspace(0, dur, dur * sr)

    if is_fake:
        # Synthesise a very regular, smooth waveform (TTS-like)
        freqs  = rng.uniform(100, 300, size=3)
        wave   = sum(np.sin(2 * np.pi * f * t) * rng.uniform(0.2, 0.5)
                     for f in freqs)
        # Tiny amount of noise
        wave  += rng.normal(0, 0.01, len(t))
        # Steady amplitude envelope
        envelope = np.ones_like(t)
    else:
        # Simulate natural speech: pitch variation, amplitude modulation
        base_freq = rng.uniform(80, 200)
        vibrato   = 1 + 0.04 * np.sin(2 * np.pi * 5 * t)
        wave      = np.sin(2 * np.pi * base_freq * vibrato * t)
        # Harmonic overtones
        for h in range(2, 7):
            wave += (1 / h) * np.sin(2 * np.pi * base_freq * h * vibrato * t)
        # Natural amplitude envelope (breath groups)
        syllable_rate = rng.uniform(3, 6)
        envelope = 0.5 + 0.5 * np.sin(2 * np.pi * syllable_rate * t)
        wave    *= envelope
        wave    += rng.normal(0, 0.05, len(t))  # more noise

    # Normalise
    wave = wave / (np.abs(wave).max() + 1e-9)
    return wave.astype(np.float32)


def build_synthetic_dataset(n_samples: int = 300, rng_seed: int = RANDOM_SEED):
    """Return (X, y) purely from synthetic waveforms."""
    log.info(f"Building synthetic dataset with {n_samples} samples per class …")
    rng  = np.random.default_rng(rng_seed)
    X, y = [], []

    for label, is_fake in [(0, False), (1, True)]:
        for _ in range(n_samples):
            wave = _make_synthetic_voice(is_fake, rng)
            feat = extract_features_from_array(wave, SAMPLE_RATE)
            X.append(feat)
            y.append(label)

    return np.array(X), np.array(y)


# ────────────────────────────────────────────────────────────
# 3. Load real audio files (if present in dataset/)
# ────────────────────────────────────────────────────────────

def load_real_dataset():
    """Try to load audio files from dataset/real and dataset/fake."""
    real_dir = os.path.join(DATASET_DIR, "real")
    fake_dir = os.path.join(DATASET_DIR, "fake")
    exts     = {".wav", ".mp3", ".flac", ".ogg"}

    X, y = [], []
    for label, folder in [(0, real_dir), (1, fake_dir)]:
        if not os.path.isdir(folder):
            continue
        files = [f for f in os.listdir(folder) if os.path.splitext(f)[1].lower() in exts]
        log.info(f"  Found {len(files)} files in {'real' if label == 0 else 'fake'}/")
        for fname in files:
            feat = extract_features_from_file(os.path.join(folder, fname))
            if feat is not None:
                X.append(feat)
                y.append(label)
    return np.array(X), np.array(y)


# ────────────────────────────────────────────────────────────
# 4. Main training routine
# ────────────────────────────────────────────────────────────

def train():
    log.info("=== Deepfake Voice Detector — Model Training ===")

    # Try real files first
    X_real, y_real = load_real_dataset()
    if len(X_real) >= 20:
        log.info(f"Using real audio dataset: {len(X_real)} samples")
        X, y = X_real, y_real
    else:
        log.info("Real audio files insufficient — using synthetic dataset")
        X, y = build_synthetic_dataset(n_samples=400)

    log.info(f"Dataset: {len(X)} samples, "
             f"{(y==0).sum()} real / {(y==1).sum()} fake")
    log.info(f"Feature vector length: {X.shape[1]}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    # Pipeline: scaler + Random Forest
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=4,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )),
    ])

    log.info("Training Random Forest …")
    pipeline.fit(X_train, y_train)

    # Evaluation
    y_pred = pipeline.predict(X_test)
    log.info("\n" + classification_report(y_test, y_pred,
             target_names=["Human", "AI/Deepfake"]))
    log.info(f"Confusion matrix:\n{confusion_matrix(y_test, y_pred)}")

    cv = cross_val_score(pipeline, X, y, cv=5, scoring="f1_weighted")
    log.info(f"5-fold CV F1: {cv.mean():.3f} ± {cv.std():.3f}")

    # Save
    joblib.dump(pipeline, MODEL_PATH)
    log.info(f"Model saved → {MODEL_PATH}")


if __name__ == "__main__":
    train()
