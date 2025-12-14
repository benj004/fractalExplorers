# fractal_rule_search.py
# A small "computational universe" search: vary parameters in an iteration rule,
# render an escape-time image, score it, and save the interesting ones.
# z = (z**p) + a*z + c

import os
import numpy as np
import matplotlib.pyplot as plt

try:
    from numba import njit
    USE_NUMBA = True
except Exception:
    USE_NUMBA = False

OUTDIR = "rule_search_results"
os.makedirs(OUTDIR, exist_ok=True)

def score_image(img):
    # img is float array; 0 means inside-set.
    # Score = gradient energy + entropy of nonzero values
    gy, gx = np.gradient(img)
    grad_energy = float(np.mean(gx*gx + gy*gy))

    nz = img[img > 0]
    if nz.size < 100:
        return 0.0
    # histogram entropy
    hist, _ = np.histogram(nz, bins=64, density=True)
    hist = hist[hist > 0]
    entropy = float(-np.sum(hist * np.log(hist)))
    return grad_energy + 0.5 * entropy

def make_grid(width, height, center=(-0.5, 0.0), scale=1.6):
    aspect = height / width
    re = np.linspace(center[0]-scale, center[0]+scale, width)
    im = np.linspace(center[1]-scale*aspect, center[1]+scale*aspect, height)
    return re[None, :] + 1j * im[:, None]

if USE_NUMBA:
    from numba import njit

    @njit
    def render_custom(width, height, iters, center_re, center_im, scale, p, a_re, a_im):
        aspect = height / width
        re_min = center_re - scale
        re_max = center_re + scale
        im_min = center_im - scale * aspect
        im_max = center_im + scale * aspect

        img = np.zeros((height, width), np.float64)

        for y in range(height):
            cim = im_min + (im_max - im_min) * (y / (height - 1))
            for x in range(width):
                cre = re_min + (re_max - re_min) * (x / (width - 1))
                c = complex(cre, cim)

                z = 0.0 + 0.0j
                a = complex(a_re, a_im)

                n = 0
                while n < iters and (z.real*z.real + z.imag*z.imag) <= 4.0:
                    # RULE FAMILY:
                    # z <- z^p + a*z + c
                    z = (z**p) + a*z + c
                    n += 1

                if n == iters:
                    img[y, x] = 0.0
                else:
                    mag = np.sqrt(z.real*z.real + z.imag*z.imag)
                    if mag <= 1e-12:
                        img[y, x] = n
                    else:
                        img[y, x] = n + 1.0 - np.log(np.log(mag)) / np.log(2.0)

        return img

else:
    def render_custom(width, height, iters, center, scale, p, a):
        C = make_grid(width, height, center=center, scale=scale)
        Z = np.zeros_like(C)
        escape = np.zeros(C.shape, dtype=np.float64)
        mask = np.ones(C.shape, dtype=bool)

        for n in range(1, iters + 1):
            # RULE FAMILY:
            # z <- z^p + a*z + c
            Z[mask] = (Z[mask]**p) + a*Z[mask] + C[mask]

            escaped_now = mask & (np.abs(Z) > 2.0)
            if escaped_now.any():
                escape[escaped_now] = n + 1.0 - np.log(np.log(np.abs(Z[escaped_now]))) / np.log(2.0)
                mask[escaped_now] = False

            if not mask.any():
                break

        return escape

def main():
    width, height = 600, 400
    iters = 220
    center = (-0.5, 0.0)
    scale = 1.6

    # Search space (edit freely):
    powers = [2, 3, 4]
    a_re_vals = np.linspace(-0.6, 0.6, 9)
    a_im_vals = np.linspace(-0.6, 0.6, 9)

    keep_top = 25
    best = []  # list of (score, params, filename)

    total = 0
    for p in powers:
        for a_re in a_re_vals:
            for a_im in a_im_vals:
                total += 1
                if USE_NUMBA:
                    img = render_custom(width, height, iters, center[0], center[1], scale, p, float(a_re), float(a_im))
                else:
                    img = render_custom(width, height, iters, center, scale, p, a_re + 1j*a_im)

                sc = score_image(img)
                if sc <= 0:
                    continue

                # maintain top-K
                best.append((sc, (p, float(a_re), float(a_im))))
                best.sort(key=lambda t: t[0], reverse=True)
                best = best[:keep_top]

                print(f"[{total}] p={p} a={a_re:+.2f}{a_im:+.2f}i score={sc:.3f}")

    # Save the winners
    for rank, (sc, (p, a_re, a_im)) in enumerate(best, start=1):
        if USE_NUMBA:
            img = render_custom(width, height, iters, center[0], center[1], scale, p, a_re, a_im)
        else:
            img = render_custom(width, height, iters, center, scale, p, a_re + 1j*a_im)

        fname = f"{OUTDIR}/rank{rank:02d}_p{p}_a{a_re:+.2f}_{a_im:+.2f}i_score{sc:.3f}.png"
        plt.figure(figsize=(8, 5))
        plt.imshow(img, origin="lower", cmap="magma")
        plt.axis("off")
        plt.title(f"p={p}, a={a_re:+.2f}{a_im:+.2f}i, score={sc:.3f}")
        plt.savefig(fname, dpi=200, bbox_inches="tight")
        plt.close()
        print("Saved", fname)

if __name__ == "__main__":
    main()
