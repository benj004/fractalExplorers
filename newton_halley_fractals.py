# newton_halley_fractals.py
# Basin fractals for root-finding methods.
# Choose method: "newton" or "halley"
# Choose polynomial by coefficients (highest degree first).
import matplotlib
matplotlib.use("QtAgg")

import numpy as np
import matplotlib.pyplot as plt

try:
    from numba import njit
    USE_NUMBA = True
except Exception:
    USE_NUMBA = False

def poly_eval(coeffs, z):
    # coeffs highest degree first
    v = 0
    for c in coeffs:
        v = v * z + c
    return v

def poly_deriv(coeffs):
    n = len(coeffs) - 1
    return np.array([coeffs[i] * (n - i) for i in range(n)], dtype=np.complex128)

def poly_second_deriv(coeffs):
    d1 = poly_deriv(coeffs)
    return poly_deriv(d1)

def find_roots(coeffs):
    # For modest degrees, numpy.roots is fine
    return np.roots(coeffs)

if USE_NUMBA:
    from numba import njit

    @njit
    def render_basins(width, height, iters, center_re, center_im, scale,
                      method_code,
                      coeffs_re, coeffs_im,
                      d1_re, d1_im,
                      d2_re, d2_im,
                      roots_re, roots_im,
                      tol=1e-6):
        # method_code: 0=Newton, 1=Halley
        aspect = height / width
        re_min = center_re - scale
        re_max = center_re + scale
        im_min = center_im - scale * aspect
        im_max = center_im + scale * aspect

        basin = -np.ones((height, width), np.int32)
        steps = np.zeros((height, width), np.int32)

        deg = len(coeffs_re) - 1

        def peval(cre, cim, zr, zi):
            # evaluate polynomial with Horner in complex arithmetic
            vr, vi = 0.0, 0.0
            for k in range(deg + 1):
                cr, ci = coeffs_re[k], coeffs_im[k]
                # v = v*z + c
                # (vr+ivi)*(zr+izi) = (vr*zr - vi*zi) + i(vr*zi + vi*zr)
                nr = vr*zr - vi*zi + cr
                ni = vr*zi + vi*zr + ci
                vr, vi = nr, ni
            return vr, vi

        def deval(dre, dim, zr, zi):
            # evaluate derivative poly given arrays dre/dim
            ddeg = len(dre) - 1
            vr, vi = 0.0, 0.0
            for k in range(ddeg + 1):
                cr, ci = dre[k], dim[k]
                nr = vr*zr - vi*zi + cr
                ni = vr*zi + vi*zr + ci
                vr, vi = nr, ni
            return vr, vi

        for y in range(height):
            zi0 = im_min + (im_max - im_min) * (y / (height - 1))
            for x in range(width):
                zr0 = re_min + (re_max - re_min) * (x / (width - 1))
                zr, zi = zr0, zi0

                n = 0
                for n in range(1, iters + 1):
                    fr, fi = peval(0.0, 0.0, zr, zi)
                    f1r, f1i = deval(d1_re, d1_im, zr, zi)

                    # if derivative too small, bail
                    denom = f1r*f1r + f1i*f1i
                    if denom < 1e-18:
                        break

                    if method_code == 0:
                        # Newton: z <- z - f/f'
                        # f/f' = (f * conj(f')) / |f'|^2
                        # conj(f') = (f1r, -f1i)
                        q_r = (fr*f1r + fi*f1i) / denom
                        q_i = (fi*f1r - fr*f1i) / denom
                        zr -= q_r
                        zi -= q_i
                    else:
                        # Halley:
                        # z <- z - (2 f f') / (2 (f')^2 - f f'')
                        f2r, f2i = deval(d2_re, d2_im, zr, zi)

                        # numerator: 2 f f'
                        # f f' = (fr*f1r - fi*f1i) + i(fr*f1i + fi*f1r)
                        nmr = 2.0 * (fr*f1r - fi*f1i)
                        nmi = 2.0 * (fr*f1i + fi*f1r)

                        # denom: 2 (f')^2 - f f''
                        # (f')^2:
                        f1sq_r = (f1r*f1r - f1i*f1i)
                        f1sq_i = (2.0*f1r*f1i)
                        # 2 (f')^2:
                        dmr = 2.0 * f1sq_r
                        dmi = 2.0 * f1sq_i
                        # f f'':
                        ff2_r = (fr*f2r - fi*f2i)
                        ff2_i = (fr*f2i + fi*f2r)
                        dmr -= ff2_r
                        dmi -= ff2_i

                        dden = dmr*dmr + dmi*dmi
                        if dden < 1e-18:
                            break

                        # (numerator / denom)
                        q_r = (nmr*dmr + nmi*dmi) / dden
                        q_i = (nmi*dmr - nmr*dmi) / dden
                        zr -= q_r
                        zi -= q_i

                    # check convergence to any root
                    for ri in range(len(roots_re)):
                        dr = zr - roots_re[ri]
                        di = zi - roots_im[ri]
                        if dr*dr + di*di < tol*tol:
                            basin[y, x] = ri
                            steps[y, x] = n
                            n = iters + 1
                            break
                    if n == iters + 1:
                        break

        return basin, steps

def colorize(basin, steps, num_roots, iters):
    # Map root index to hue-ish palette via matplotlib colormap;
    # brightness encodes speed.
    import matplotlib.cm as cm
    cmap = cm.get_cmap("hsv", num_roots)

    img = np.zeros((basin.shape[0], basin.shape[1], 3), dtype=np.float64)
    for r in range(num_roots):
        mask = basin == r
        if not np.any(mask):
            continue
        rgb = np.array(cmap(r)[:3])
        # faster convergence -> brighter
        brightness = 1.0 - (steps[mask] / max(1, iters))
        img[mask] = rgb * brightness[:, None]

    # non-converged stays black
    return img

def main():
    # Example polynomial: z^3 - 1
    # coeffs = [1, 0, 0, -1]
    # Try others like: z^5 - 1 -> [1,0,0,0,0,-1]
    coeffs = np.array([1, 0, 0, -1], dtype=np.complex128)

    method = "newton"   # "newton" or "halley"
    width, height = 900, 600
    iters = 40
    center = (0.0, 0.0)
    scale = 2.0
    tol = 1e-6

    roots = find_roots(coeffs)
    d1 = poly_deriv(coeffs)
    d2 = poly_second_deriv(coeffs)

    if USE_NUMBA:
        basin, steps = render_basins(
            width, height, iters,
            float(center[0]), float(center[1]), float(scale),
            0 if method == "newton" else 1,
            np.real(coeffs).astype(np.float64), np.imag(coeffs).astype(np.float64),
            np.real(d1).astype(np.float64), np.imag(d1).astype(np.float64),
            np.real(d2).astype(np.float64), np.imag(d2).astype(np.float64),
            np.real(roots).astype(np.float64), np.imag(roots).astype(np.float64),
            tol=tol
        )
    else:
        # Pure numpy fallback (slower): iterate each pixel in Python loops
        # (kept simple; recommend numba for performance)
        aspect = height / width
        re = np.linspace(center[0]-scale, center[0]+scale, width)
        im = np.linspace(center[1]-scale*aspect, center[1]+scale*aspect, height)
        Z0 = re[None, :] + 1j * im[:, None]
        basin = -np.ones((height, width), dtype=np.int32)
        steps = np.zeros((height, width), dtype=np.int32)

        for y in range(height):
            for x in range(width):
                z = Z0[y, x]
                for n in range(1, iters + 1):
                    f = poly_eval(coeffs, z)
                    f1 = poly_eval(d1, z)
                    if abs(f1) < 1e-12:
                        break
                    if method == "newton":
                        z = z - f / f1
                    else:
                        f2 = poly_eval(d2, z)
                        denom = 2*(f1*f1) - f*f2
                        if abs(denom) < 1e-12:
                            break
                        z = z - (2*f*f1) / denom

                    # check convergence
                    dists = np.abs(z - roots)
                    ri = int(np.argmin(dists))
                    if dists[ri] < tol:
                        basin[y, x] = ri
                        steps[y, x] = n
                        break

    img = colorize(basin, steps, len(roots), iters)

    plt.figure(figsize=(10, 6))
    plt.imshow(img, origin="lower")
    plt.axis("off")
    plt.title(f"{method.title()} basin fractal for polynomial coeffs={coeffs.tolist()}")
    plt.show()

if __name__ == "__main__":
    main()
