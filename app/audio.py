import numpy as np

LABELS = ("anger", "happiness", "sadness")
RATE, WINDOW, HOP = 16000, 40000, 20000


def prepare(raw):
    if len(raw) != 2 * WINDOW:
        raise ValueError("invalid_pcm_size")
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
    std = x.std(dtype=np.float64)
    if std < 0.001:
        return None, "low_signal"
    if np.mean(np.abs(x) >= .999) >= .01:
        return None, "clipping"
    return ((x - x.mean(dtype=np.float64)) / std).astype(np.float32), None


def probabilities(values):
    p = np.asarray(values, dtype=float)
    if (p.shape != (3,) or not np.isfinite(p).all() or (p < 0).any()
            or (p > 1).any() or abs(p.sum()-1) > 1e-5):
        raise ValueError("invalid_prediction")
    return dict(zip(LABELS, p.tolist()))
