"""
utils.py
--------
Audio processing and MFCC feature extraction utilities shared between
train_model.py and the Flask prediction endpoint.
"""

import io
import logging
import numpy as np

log = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
N_MFCC      = 40
MIN_DURATION = 0.5   # seconds


class AudioTooShortError(ValueError):
    pass


class UnsupportedFormatError(ValueError):
    pass


def load_audio(file_bytes: bytes, filename: str = "") -> tuple[np.ndarray, int]:
    """
    Load audio from raw bytes.
    Returns (waveform_float32, sample_rate).
    Raises UnsupportedFormatError / AudioTooShortError on bad input.
    """
    try:
        import librosa
        import soundfile as sf
    except ImportError as e:
        raise ImportError(f"Missing dependency: {e}. pip install librosa soundfile")

    buf = io.BytesIO(file_bytes)
    try:
        y, sr = sf.read(buf, dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = y.mean(axis=1)          # stereo → mono
    except Exception:
        # soundfile can't handle mp3; fall back to librosa
        buf.seek(0)
        try:
            y, sr = librosa.load(buf, sr=None, mono=True)
        except Exception as ex:
            raise UnsupportedFormatError(f"Cannot decode audio: {ex}") from ex

    duration = len(y) / sr
    if duration < MIN_DURATION:
        raise AudioTooShortError(
            f"Audio is only {duration:.2f}s — minimum is {MIN_DURATION}s."
        )

    log.debug(f"Loaded audio: {duration:.2f}s @ {sr} Hz")
    return y, sr


def extract_features(y: np.ndarray, sr: int) -> np.ndarray:
    """
    Extract a rich feature vector from a mono float32 waveform.
    Returns a 1-D numpy array (same shape as used during training).
    """
    import librosa

    if sr != SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE)
        sr = SAMPLE_RATE

    # Pad / truncate to at least 1 s (librosa needs enough frames)
    min_len = sr
    if len(y) < min_len:
        y = np.pad(y, (0, min_len - len(y)))

    mfcc   = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    delta  = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    features = []
    for mat in [mfcc, delta, delta2]:
        features.extend([mat.mean(axis=1), mat.std(axis=1)])

    spec_centroid  = librosa.feature.spectral_centroid(y=y, sr=sr)
    spec_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    spec_rolloff   = librosa.feature.spectral_rolloff(y=y, sr=sr)
    zcr            = librosa.feature.zero_crossing_rate(y)

    for feat in [spec_centroid, spec_bandwidth, spec_rolloff, zcr]:
        features.append([feat.mean(), feat.std()])

    return np.concatenate(features)


def process_audio_file(file_bytes: bytes, filename: str = "") -> np.ndarray:
    """Full pipeline: bytes → feature vector."""
    y, sr = load_audio(file_bytes, filename)
    return extract_features(y, sr)
