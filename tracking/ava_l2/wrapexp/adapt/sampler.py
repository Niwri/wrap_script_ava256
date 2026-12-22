import numpy as np
def select(mag, L, key_step=10, max_gap=None):
    """Frames to track in one segment: every key_step-th frame (+last) always, plus intermediate frames whenever the optical-flow path length
    accumulated since the last selected frame reaches L px (face-crop mean flow).  Returns sorted frame indices."""
    n = len(mag); keys = set(range(0, n, key_step)) | {n - 1}; sel = []; acc = 0.0; last = 0
    for i in range(n):
        acc += mag[i] if i > last else 0.0
        if i in keys or acc >= L: sel.append(i); acc = 0.0; last = i
    return sorted(set(sel))
