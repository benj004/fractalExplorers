import numpy as np
import matplotlib
matplotlib.use("QtAgg")  # ensures interactive window
import matplotlib.pyplot as plt
import numba
from threading import Timer

# ---------- polynomial utilities ----------
def poly_eval(coeffs, z):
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

# ---------- numba-optimized iteration ----------
@numba.jit(nopython=True)
def poly_eval_numba(coeffs, z):
    """Evaluate polynomial at z (numba-compatible)"""
    v = 0.0 + 0.0j
    for c in coeffs:
        v = v * z + c
    return v

@numba.jit(nopython=True, parallel=True)
def iterate_basin_numba(Z0, coeffs, d1, d2, roots, iters, tol, use_halley):
    """Fast iteration using numba JIT compilation"""
    height, width = Z0.shape
    num_roots = len(roots)
    basin = -np.ones((height, width), dtype=np.int32)
    steps = np.zeros((height, width), dtype=np.int32)
    
    for y in numba.prange(height):
        for x in range(width):
            z = Z0[y, x]
            for n in range(1, iters + 1):
                f = poly_eval_numba(coeffs, z)
                f1 = poly_eval_numba(d1, z)
                
                if abs(f1) < 1e-14:
                    break
                
                if use_halley:
                    f2 = poly_eval_numba(d2, z)
                    denom = 2.0 * (f1 * f1) - f * f2
                    if abs(denom) < 1e-14:
                        break
                    z = z - (2.0 * f * f1) / denom
                else:
                    z = z - f / f1
                
                # Check convergence to closest root
                min_dist = abs(z - roots[0])
                ri = 0
                for i in range(1, num_roots):
                    dist = abs(z - roots[i])
                    if dist < min_dist:
                        min_dist = dist
                        ri = i
                
                if min_dist < tol:
                    basin[y, x] = ri
                    steps[y, x] = n
                    break
    
    return basin, steps


def basin_render(width, height, center, scale, iters, coeffs, method="newton", tol=1e-6):
    # Complex plane grid: pixels are initial guesses z0
    aspect = height / width
    re = np.linspace(center[0] - scale, center[0] + scale, width)
    im = np.linspace(center[1] - scale * aspect, center[1] + scale * aspect, height)
    Z0 = re[None, :] + 1j * im[:, None]

    roots = np.roots(coeffs)
    d1 = poly_deriv(coeffs)
    d2 = poly_second_deriv(coeffs)

    # Use optimized numba function
    use_halley = (method == "halley")
    basin, steps = iterate_basin_numba(Z0, coeffs, d1, d2, roots, iters, tol, use_halley)

    return basin, steps, roots

def colorize(basin, steps, num_roots, iters):
    # Root index -> color; convergence speed -> brightness
    import matplotlib as mpl
    cmap = mpl.colormaps.get_cmap("hsv").resampled(max(num_roots, 1))

    img = np.zeros((basin.shape[0], basin.shape[1], 3), dtype=np.float64)
    for r in range(num_roots):
        mask = basin == r
        if not np.any(mask):
            continue
        rgb = np.array(cmap(r)[:3])
        brightness = 1.0 - (steps[mask] / max(1, iters))
        img[mask] = rgb * brightness[:, None]
    return img

# ---------- explorer ----------
class BasinExplorer:
    def __init__(self):
        self.width, self.height = 900, 600
        self.center = (0.0, 0.0)
        self.scale = 2.0
        self.iters = 40
        self.tol = 1e-6
        self.method = "newton"

        # z^3 - 1
        self.coeffs = np.array([1, 0, 0, -1], dtype=np.complex128)

        self.fig, self.ax = plt.subplots(figsize=(10, 6))
        self.im_artist = None

        # Performance optimizations
        self.draft_mode = False
        self.draft_scale = 0.4  # 40% resolution while interacting
        self.redraw_timer = None
        self.pending_center = None
        self.pending_scale = None

        self.fig.canvas.mpl_connect("scroll_event", self.on_scroll)
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

        print("Controls:")
        print("  Scroll wheel: Zoom in/out")
        print("  Left click: Recenter")
        print("  'h': Toggle Newton/Halley method")
        print("  '[' / ']': Decrease/increase iterations")
        print("  'r': Reset view")
        print("  's': Save image")
        print("  'q': Quit")

        self.draw()
        plt.show()

    def draw(self, draft=False):
        self.ax.clear()
        
        # Use lower resolution for draft mode
        w = int(self.width * self.draft_scale) if draft else self.width
        h = int(self.height * self.draft_scale) if draft else self.height
        
        basin, steps, roots = basin_render(
            w, h, self.center, self.scale, self.iters,
            self.coeffs, method=self.method, tol=self.tol
        )
        img = colorize(basin, steps, len(roots), self.iters)

        self.im_artist = self.ax.imshow(img, origin="lower", interpolation='bilinear' if draft else 'nearest')
        self.ax.axis("off")
        
        title = f"{self.method.title()} basins | f(z) coeffs={self.coeffs.tolist()} | "
        title += f"center=({self.center[0]:.4f},{self.center[1]:.4f}) scale={self.scale:.6g} iters={self.iters}"
        if draft:
            title += " [DRAFT]"
        self.ax.set_title(title)
        
        self.fig.canvas.draw_idle()

    def schedule_full_redraw(self):
        """Debounce: wait 200ms after last interaction before full redraw"""
        if self.redraw_timer is not None:
            self.redraw_timer.cancel()
        
        def do_full_redraw():
            self.draft_mode = False
            if self.pending_center is not None:
                self.center = self.pending_center
                self.pending_center = None
            if self.pending_scale is not None:
                self.scale = self.pending_scale
                self.pending_scale = None
            self.draw(draft=False)
        
        self.redraw_timer = Timer(0.2, do_full_redraw)
        self.redraw_timer.start()

    def pixel_to_complex(self, xpix, ypix):
        aspect = self.height / self.width
        re_min = self.center[0] - self.scale
        re_max = self.center[0] + self.scale
        im_min = self.center[1] - self.scale * aspect
        im_max = self.center[1] + self.scale * aspect

        re = re_min + (re_max - re_min) * (xpix / (self.width - 1))
        im = im_min + (im_max - im_min) * (ypix / (self.height - 1))
        return re, im

    def on_scroll(self, event):
        if event.xdata is None or event.ydata is None:
            return
        re, im = self.pixel_to_complex(event.xdata, event.ydata)
        # zoom around cursor point
        zoom = 0.82 if event.button == "up" else 1.22
        
        self.pending_scale = self.scale * zoom
        self.pending_center = (re, im)
        
        # Show draft immediately
        self.draft_mode = True
        self.scale = self.pending_scale
        self.center = self.pending_center
        self.draw(draft=True)
        
        # Schedule full quality redraw
        self.schedule_full_redraw()

    def on_click(self, event):
        if event.button != 1 or event.xdata is None or event.ydata is None:
            return
        re, im = self.pixel_to_complex(event.xdata, event.ydata)
        
        self.pending_center = (re, im)
        
        # Show draft immediately
        self.draft_mode = True
        self.center = self.pending_center
        self.draw(draft=True)
        
        # Schedule full quality redraw
        self.schedule_full_redraw()

    def on_key(self, event):
        if event.key == "r":
            self.center, self.scale, self.iters = (0.0, 0.0), 2.0, 40
            self.method = "newton"
            self.draw()
        elif event.key == "s":
            out = "basin_explorer.png"
            self.fig.savefig(out, dpi=200, bbox_inches="tight")
            print(f"Saved {out}")
        elif event.key == "h":
            self.method = "halley" if self.method == "newton" else "newton"
            self.draw()
        elif event.key == "]":
            self.iters += 10
            self.draw()
        elif event.key == "[":
            self.iters = max(10, self.iters - 10)
            self.draw()
        elif event.key == "q":
            plt.close(self.fig)

if __name__ == "__main__":
    BasinExplorer()
