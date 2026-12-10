"""Generate docs/img/micromotion_readme.png, the header illustration of the README.

Six panels, drawn as images (no axes, ticks or legends), each made by a micromotion function on synthetic signals whose answer is known
(micromotion.examples.standstill, or a seeded generator in this file). No recording from a
real participant is used. It needs matplotlib, which the ``docs`` extra installs::

    python scripts/generate_readme_illustration.py

Output: 1920 x 1080 px, opaque dark background, 24 px margins and 14 px gutters.
"""

from __future__ import annotations

import pathlib
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Ellipse, FancyBboxPatch  # noqa: E402

import micromotion as mm  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "img" / "micromotion_readme.png"

W, H, M, G = 1920, 1080, 24, 14
BG, PANEL = "#0b0f1a", "#101626"
LABEL, DIM = "#7d879e", "#2a3550"
INK, CYAN, ORANGE, VIOLET, TEAL = "#e5e9f2", "#4cc9f0", "#ff9f43", "#8b7cf6", "#2f8fa8"
MONO = "DejaVu Sans Mono"
INSTALL_H = 40

plt.rcParams.update({"font.family": MONO, "text.color": INK})
fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)

TOP_H = 470
BOT_H = H - 2 * M - G - TOP_H
BW = (W - 2 * M - 3 * G) / 4          # bottom-row panel width
TW1 = 1234.0                           # top row: dominant panel
TW2 = W - 2 * M - G - TW1


def panel(x, y, w, h, label, pad=0, polar=False, on_image=False):
    """Axes filling a pixel rectangle (origin top-left), without axes decoration."""
    bg = fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    bg.set_axis_off()
    bg.add_patch(plt.Rectangle((0, 0), 1, 1, transform=bg.transAxes, fc=PANEL, ec="none"))
    ax = fig.add_axes([(x + pad) / W, 1 - (y + h - pad) / H, (w - 2 * pad) / W,
                       (h - 2 * pad) / H], projection="polar" if polar else None)
    ax.set_axis_off()
    ax.set_facecolor("none")
    bbox = dict(fc=BG, ec="none", pad=3.0, alpha=0.8) if on_image else None
    lab = fig.text((x + 12) / W, 1 - (y + 12) / H, label, ha="left", va="top", fontsize=10,
                   color=LABEL if not on_image else INK, bbox=bbox, zorder=20)
    return ax


t0 = time.time()
fs = 100.0
xyz = mm.examples.standstill(fs=fs)
t = np.arange(len(xyz)) / fs
row2 = M + TOP_H + G

# 1. mocapgram, the dominant panel: twelve synthetic markers, position as colour
rows = [mm.examples.standstill(fs=fs, seed=s) for s in range(11, 23)]
mg0 = mm.mocapgram(rows, fs, bin_s=2.0)
mg = mm.mocapgram(rows, fs, bin_s=2.0, scale=1.15 * mg0["scale"])
ax = panel(M, M, TW1, TOP_H, "mm.mocapgram", on_image=True)
ax.imshow(np.nan_to_num(mg["image"], nan=0.0), aspect="auto", interpolation="nearest")

# 2. quantity of motion: band-limited speed
r = mm.qom(xyz, fs, kind="position", unit="mm")
ax = panel(M + TW1 + G, M, TW2, TOP_H, "mm.qom", pad=26)
ax.fill_between(t, 0, r.speed, color=CYAN, lw=0, alpha=0.9)
ax.axhline(r.median_mm_s, color=ORANGE, lw=1.6)
ax.set_xlim(0, 360)
ax.set_ylim(0, 12)

# 3. sway path with its 95% confidence ellipse
sel = slice(0, int(90 * fs))
xy = xyz[sel, :2] - xyz[sel, :2].mean(axis=0)
ax = panel(M, row2, BW, BOT_H, "mm.sway_geometry", pad=14)
ax.plot(xy[:, 0], xy[:, 1], color=CYAN, lw=0.9, alpha=0.9)
evals, evecs = np.linalg.eigh(np.cov(xy.T))
ang = np.degrees(np.arctan2(evecs[1, 1], evecs[0, 1]))
k = np.sqrt(5.991)  # chi-square, 2 dof, 95%
ax.add_patch(Ellipse((0, 0), 2 * k * np.sqrt(evals[1]), 2 * k * np.sqrt(evals[0]),
                     angle=ang, fc="none", ec=ORANGE, lw=1.8))
ax.set_aspect("equal", adjustable="datalim")
ax.autoscale_view()

# 4. stabilogram diffusion
sd = mm.dynamics.sda(xy[:, 0], xy[:, 1], fs=fs, maxlag=20.0)
lag, msd, dtc = sd["lags_s"], sd["msd"], sd["dtc"]
ax = panel(M + BW + G, row2, BW, BOT_H, "mm.dynamics.sda", pad=26)
ax.loglog(lag, msd, color=CYAN, lw=2.2)
lo, hi = lag[lag <= dtc], lag[lag >= dtc]
ax.loglog(lo, 2 * sd["Ds"] * lo ** (2 * sd["Hs"]), color=ORANGE, lw=1.6)
ax.loglog(hi, 2 * sd["Dl"] * hi ** (2 * sd["Hl"]), color=VIOLET, lw=1.6)
ax.axvline(dtc, color=DIM, lw=1.0)

# 5. respiration phases on a seeded synthetic breath
rf = 25.0
tb = np.arange(0, 60, 1 / rf)
rng = np.random.default_rng(3)
ph = (tb % 4.0) / 4.0
breath = np.where(ph < 0.35, -np.cos(np.pi * ph / 0.35), np.cos(np.pi * (ph - 0.35) / 0.65))
breath = breath + 0.03 * rng.standard_normal(len(tb))
rp = mm.respiratory_phases(breath, rf)
ax = panel(M + 2 * (BW + G), row2, BW, BOT_H, "mm.respiratory_phases", pad=0, on_image=True)
for key, colour in (("inspiration", TEAL), ("expiration", "#3a3566"),
                    ("post_expiration", "#a8642a")):
    ax.fill_between(tb, -1.6, 1.6, where=rp[key].astype(bool), color=colour, alpha=0.85, lw=0)
ax.plot(tb, breath, color=INK, lw=1.4)
ax.set_xlim(0.1, 16)
ax.set_ylim(-1.6, 1.6)

# 6. axial circular statistics of thirty synthetic sway axes
rng = np.random.default_rng(5)
axes_deg = rng.normal(25.0, 18.0, 30) % 180.0
ar = mm.axial_rayleigh(axes_deg)
ph6 = BOT_H - INSTALL_H - G
ax = panel(M + 3 * (BW + G), row2, BW, ph6, "mm.axial_rayleigh", pad=34, polar=True)
for a in np.radians(axes_deg):
    ax.plot([a, a + np.pi], [1, 1], color=CYAN, lw=1.3, alpha=0.5)
mu = np.radians(ar["mean_axis_deg"])
ax.plot([mu, mu + np.pi], [1, 1], color=ORANGE, lw=2.4)
ax.set_ylim(0, 1.05)

# install line, bottom-right, aligned to the margins
x = M + 3 * (BW + G)
ib = fig.add_axes([x / W, M / H, BW / W, INSTALL_H / H])
ib.set_axis_off()
ib.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.1",
                            transform=ib.transAxes, fc="#1b2336", ec=DIM, lw=1))
ib.text(0.05, 0.5, "$", color=LABEL, fontsize=14, va="center", ha="left", transform=ib.transAxes)
ib.text(0.13, 0.5, "pip install micromotion", color=INK, fontsize=14, va="center", ha="left",
        transform=ib.transAxes)

fig.savefig(OUT, dpi=100, facecolor=BG)
plt.close(fig)

from PIL import Image  # noqa: E402

im = Image.open(OUT).convert("RGB")
im.save(OUT, optimize=True)
print(f"{OUT.relative_to(ROOT)}  {im.size[0]}x{im.size[1]}  {OUT.stat().st_size / 1024:.0f} kB  "
      f"{time.time() - t0:.1f} s")
