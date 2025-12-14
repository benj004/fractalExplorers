# fractals/escape_time.py
import numpy as np

def render_escape_numpy(C, iters=200, bailout=2.0):
    Z = np.zeros_like(C)
    escape = np.zeros(C.shape, dtype=np.float64)
    mask = np.ones(C.shape, dtype=bool)

    for n in range(1, iters + 1):
        Z[mask] = Z[mask] * Z[mask] + C[mask]
        escaped = mask & (np.abs(Z) > bailout)
        escape[escaped] = n
        mask[escaped] = False
        if not mask.any():
            break

    return escape
