# fractal_zoom_studio.py
# Controls:
#   - Mouse wheel: zoom in/out at cursor
#   - Left click: recenter on click
#   - Press 'j': toggle Julia mode (Julia uses fixed c from last click)
#   - Press 'r': reset view
#   - Press 's': save PNG
#   - Press 'q': quit

import numpy as np
import matplotlib.pyplot as plt

try:
    from numba import njit
    USE_NUMBA = True
except Exception:
    USE_NUMBA = False

def _smooth_escape(count, z, bailout=2.0):
    # Smooth coloring: n + 1 - log(log|z|)/log 2
    # Only valid for escaping points
    return count + 1.0 - np.log(np.log(np.abs(z))) / np.log(2.0)

if USE_NUMBA:
    from numba import njit

    @njit
    def render_escape(width, height, center_re, center_im, scale, iters, julia, c_re, c_im):
        # scale = half-width in complex plane (real axis)
        # imag half-height respects aspect ratio
        aspect = height / width
        re_min = center_re - scale
        re_max = center_re + scale
        im_min = center_im - scale * aspect
        im_max = center_im + scale * aspect

        img = np.zeros((height, width), np.float64)
        for y in range(height):
            im = im_min + (im_max - im_min) * (y / (height - 1))
            for x in range(width):
                re = re_min + (re_max - re_min) * (x / (width - 1))

                if julia:
                    zr, zi = re, im
                    cr, ci = c_re, c_im
                else:
                    zr, zi = 0.0, 0.0
                    cr, ci = re, im

                n = 0
                # iterate z = z^2 + c
                while n < iters and (zr*zr + zi*zi) <= 4.0:
                    # (zr + i zi)^2 = (zr^2 - zi^2) + i(2zrzi)
                    zr2 = zr*zr - zi*zi + cr
                    zi2 = 2.0*zr*zi + ci
                    zr, zi = zr2, zi2
                    n += 1

                if n == iters:
                    img[y, x] = 0.0
                else:
                    # smooth escape uses |z|
                    mag = np.sqrt(zr*zr + zi*zi)
                    # avoid log issues
                    if mag <= 1e-12:
                        img[y, x] = n
                    else:
                        img[y, x] = n + 1.0 - np.log(np.log(mag)) / np.log(2.0)
        return img

else:
    def render_escape(width, height, center_re, center_im, scale, iters, julia, c_re, c_im):
        aspect = height / width
        re = np.linspace(center_re - scale, center_re + scale, width)
        im = np.linspace(center_im - scale * aspect, center_im + scale * aspect, height)
        C = re[None, :] + 1j * im[:, None]

        if julia:
            Z = C.copy()
            Cc = (c_re + 1j * c_im) * np.ones_like(C)
        else:
            Z = np.zeros_like(C)
            Cc = C

        escape = np.zeros(C.shape, dtype=np.float64)
        mask = np.ones(C.shape, dtype=bool)

        for n in range(1, iters + 1):
            Z[mask] = Z[mask] * Z[mask] + Cc[mask]
            escaped_now = mask & (np.abs(Z) > 2.0)
            if escaped_now.any():
                escape[escaped_now] = _smooth_escape(n, Z[escaped_now])
                mask[escaped_now] = False
            if not mask.any():
                break

        # inside-set points stay 0
        return escape

class FractalViewer:
    def __init__(self, width=900, height=600, iters=300):
        self.width = width
        self.height = height
        self.iters = iters

        self.center_re = -0.5
        self.center_im = 0.0
        self.scale = 1.6  # half-width in complex plane

        self.julia = False
        self.c_re = -0.8
        self.c_im = 0.156

        self.fig, self.ax = plt.subplots(figsize=(10, 6))
        self.im_artist = None
        self._draw()

        self.fig.canvas.mpl_connect("scroll_event", self.on_scroll)
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

        self.ax.set_title(self._title())
        plt.show()

    def _title(self):
        mode = "Julia" if self.julia else "Mandelbrot"
        return f"{mode} | center=({self.center_re:.6f}, {self.center_im:.6f}) scale={self.scale:.6g} iters={self.iters}  [j toggle, r reset, s save]"

    def _pixel_to_complex(self, xpix, ypix):
        aspect = self.height / self.width
        re_min = self.center_re - self.scale
        re_max = self.center_re + self.scale
        im_min = self.center_im - self.scale * aspect
        im_max = self.center_im + self.scale * aspect
        re = re_min + (re_max - re_min) * (xpix / (self.width - 1))
        im = im_min + (im_max - im_min) * (ypix / (self.height - 1))
        return re, im

    def _draw(self):
        img = render_escape(
            self.width, self.height,
            self.center_re, self.center_im, self.scale,
            self.iters,
            self.julia, self.c_re, self.c_im
        )
        if self.im_artist is None:
            self.im_artist = self.ax.imshow(img, origin="lower", cmap="magma")
            self.ax.axis("off")
        else:
            self.im_artist.set_data(img)
        self.ax.set_title(self._title())
        self.fig.canvas.draw_idle()

    def on_scroll(self, event):
        if event.xdata is None or event.ydata is None:
            return
        # Zoom around cursor location
        xpix = int(event.xdata)
        ypix = int(event.ydata)
        re_cur, im_cur = self._pixel_to_complex(xpix, ypix)

        zoom_factor = 0.82 if event.button == "up" else 1.22
        self.scale *= zoom_factor

        # Adjust center so cursor point stays under cursor (approx)
        self.center_re = re_cur
        self.center_im = im_cur

        self._draw()

    def on_click(self, event):
        if event.button != 1 or event.xdata is None or event.ydata is None:
            return
        xpix = int(event.xdata)
        ypix = int(event.ydata)
        re, im = self._pixel_to_complex(xpix, ypix)

        # In Mandelbrot mode, use click to set Julia's c
        self.c_re, self.c_im = re, im
        # Also recenter
        self.center_re, self.center_im = re, im
        self._draw()

    def on_key(self, event):
        if event.key == "j":
            self.julia = not self.julia
            self._draw()
        elif event.key == "r":
            self.center_re, self.center_im, self.scale = -0.5, 0.0, 1.6
            self._draw()
        elif event.key == "s":
            fname = "fractal_view.png"
            self.fig.savefig(fname, dpi=200, bbox_inches="tight")
            print(f"Saved {fname}")
        elif event.key == "q":
            plt.close(self.fig)

if __name__ == "__main__":
    FractalViewer()
