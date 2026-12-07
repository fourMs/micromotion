"""Generate the figures used in the README and the documentation.

Every figure here is real output of the package, computed on synthetic signals whose
answer is known, in the same way the test suite builds its inputs. It needs matplotlib,
which the ``docs`` extra installs. Run it from the repository root after changing anything
the figures depend on::

    pip install -e ".[docs]"
    python docs/img/make_figures.py

Nothing in the package imports this file, and no figure is checked by a test. The point
is that a reader can rerun it and get the same picture.
"""

from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import micromotion as mm  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent

INK = "#1c1c1c"
MUTED = "#6b6b6b"
GRID = "#dcdcda"
BLUE = "#1f6fb2"
ORANGE = "#c85a1e"
GREY = "#b0b0ae"

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "savefig.dpi": 110,
    }
)


# The generator these figures are drawn from lives in the package now, as
# `micromotion.examples`, so that the documentation's own examples can be run by a
# reader with no data of their own. It was defined here first and copied nowhere; this
# import is what keeps it that way, since a figure drawn from a private copy of the
# signal would drift away from the one the quickstart shows.
standstill = mm.examples.standstill


def figure_qom() -> None:
    """Quantity of motion on the synthetic recording, and the same series in bins."""
    fs = 100.0
    xyz = standstill(fs=fs)
    r = mm.qom(xyz, fs, kind="position", unit="mm")
    bins = r.binned(5.0)
    t = np.arange(r.n_samples) / fs

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(7.2, 4.2), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )

    ax1.plot(t, r.speed, color=BLUE, linewidth=0.4, alpha=0.7)
    ax1.axhline(r.median_mm_s, color=ORANGE, linewidth=1.6, linestyle="--")
    ax1.axhline(r.mean_mm_s, color=MUTED, linewidth=1.2, linestyle=":")
    ax1.set_ylim(0, 12)
    ax1.annotate(
        f"median {r.median_mm_s:.2f} mm/s",
        xy=(0.5, 11.4), ha="left", va="top", color=ORANGE, fontsize=8,
    )
    ax1.annotate(
        f"mean {r.mean_mm_s:.2f} mm/s",
        xy=(0.5, 9.9), ha="left", va="top", color=MUTED, fontsize=8,
    )
    ax1.set_ylabel("speed (mm/s)")
    ax1.set_title("Band-limited speed of a synthetic head marker, 0.2–5 Hz", loc="left")
    ax1.grid(axis="y")
    ax1.set_axisbelow(True)

    ok = bins.edge == "ok"
    ax2.bar(
        bins.time_s[ok], bins.qom_mm_s[ok], width=4.2, align="edge",
        color=BLUE, label="ok",
    )
    ax2.bar(
        bins.time_s[~ok], bins.qom_mm_s[~ok], width=4.2, align="edge",
        color=GREY, label="filter transient",
    )
    ax2.set_ylabel("5 s bins (mm/s)")
    ax2.set_xlabel("time (s)")
    ax2.legend(loc="upper left", ncol=2)
    ax2.grid(axis="y")
    ax2.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(HERE / "qom-standstill.png", bbox_inches="tight")
    plt.close(fig)
    print(f"qom-standstill.png  mean {r.mean_mm_s:.3f}  median {r.median_mm_s:.3f} mm/s")


def figure_rolloff() -> None:
    """How much of a pure tone survives each band, against the analytic answer."""
    fs, amp, dur_s = 200.0, 3.0, 240.0
    t = np.arange(0, dur_s, 1 / fs)
    tones = [0.3, 0.5, 1.0, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0]

    rows = {"micromotion": [], "wideband": []}
    for band in rows:
        for f in tones:
            x = amp * np.sin(2 * np.pi * f * t)
            r = mm.qom(x, fs, kind="position", unit="mm", band=band)
            trim = r.edge_samples
            got = float(np.mean(np.abs(r.speed[trim:-trim])))
            rows[band].append(got / (amp * 2 * np.pi * f * 2 / np.pi))

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.axhline(1.0, color=GRID, linewidth=1.0)
    ax.plot(tones, rows["micromotion"], color=BLUE, linewidth=2.0, marker="o",
            markersize=4, label="BAND, 0.2–5 Hz")
    ax.plot(tones, rows["wideband"], color=ORANGE, linewidth=2.0, marker="s",
            markersize=4, label="WIDEBAND, 0.2–10 Hz")
    ax.set_xlabel("tone frequency (Hz)")
    ax.set_ylabel("recovered / analytic speed")
    ax.set_ylim(0, 1.15)
    ax.set_title("A band edge is not a content boundary", loc="left")
    ax.legend(loc="lower left")
    ax.grid(axis="y")
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(HERE / "band-rolloff.png", bbox_inches="tight")
    plt.close(fig)
    for band, vals in rows.items():
        pairs = ", ".join(f"{f:g}:{v:.3f}" for f, v in zip(tones, vals))
        print(f"band-rolloff.png  {band}  {pairs}")


def figure_zero_triplets() -> None:
    """What 0.1 per cent of gap frames does to a path length, and to a median."""
    fs = 100.0
    xyz = standstill(fs=fs)
    holed = xyz.copy()
    rng = np.random.default_rng(11)
    # Dropped frames arrive in short runs rather than one at a time, which is what an
    # occluded marker looks like: nine bursts of four frames, 0.1 per cent of the file.
    for start in rng.choice(len(holed) - 10, size=9, replace=False):
        holed[start:start + 4] = 0.0

    clean_path = mm.path_length(xyz)["path"]
    holed_path = mm.path_length(holed)["path"]
    clean_med = mm.qom(xyz, fs, kind="position", unit="mm").median_mm_s
    holed_med = mm.qom(holed, fs, kind="position", unit="mm").median_mm_s

    fig, ax = plt.subplots(figsize=(6.0, 2.9))
    labels = ["path length\n(metres)", "median quantity of motion\n(mm/s)"]
    clean = [clean_path / 1000.0, clean_med]
    holed_v = [holed_path / 1000.0, holed_med]
    y = np.arange(len(labels))
    ax.barh(y + 0.19, clean, height=0.32, color=BLUE, label="gaps as NaN")
    ax.barh(y - 0.19, holed_v, height=0.32, color=ORANGE, label="gaps left as zero triplets")
    for k in range(len(labels)):
        ax.annotate(f"{clean[k]:.2f}", (clean[k], y[k] + 0.19), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=8, color=MUTED)
        ax.annotate(f"{holed_v[k]:.2f}", (holed_v[k], y[k] - 0.19), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=8, color=MUTED)
    ax.set_yticks(y, labels)
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xlim(1.5, 90)
    ax.set_xticks([2, 5, 10, 20, 50])
    ax.set_xticklabels(["2", "5", "10", "20", "50"])
    ax.set_xlabel("value (log scale)")
    ax.set_title("0.1 per cent of frames written as (0, 0, 0)", loc="left")
    ax.legend(loc="upper right")
    ax.grid(axis="x")
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(HERE / "zero-triplets.png", bbox_inches="tight")
    plt.close(fig)
    print(
        f"zero-triplets.png  path {clean_path / 1000:.2f} -> {holed_path / 1000:.2f} m; "
        f"median {clean_med:.2f} -> {holed_med:.2f} mm/s"
    )


def figure_one_measure() -> None:
    """The package's headline claim, drawn: one number from three devices.

    The same synthetic body motion is presented three ways -- as optical position at
    100 Hz, as the acceleration a body-worn sensor would report, and as position
    sampled at 50 Hz -- and reduced by the same band. If the shared abstraction really
    is the frequency band rather than the device, the three medians agree.

    The gyroscope-free acceleration route is the honest one to draw: it is derived from
    the same trajectory, so any disagreement here is the pipeline's and not the body's.
    """
    fs = 100.0
    xyz = standstill(fs=fs)

    optical = mm.qom(xyz, fs, kind="position", unit="mm")

    worn = mm.qom(mm.examples.worn_acceleration(fs=fs), fs,
                  kind="acceleration", unit="m/s^2")

    fs_low = 50.0
    slow = mm.qom(xyz[::2], fs_low, kind="position", unit="mm")

    names = ["optical position\n100 Hz", "worn accelerometer\n100 Hz",
             "optical position\n50 Hz"]
    vals = [optical.median_mm_s, worn.median_mm_s, slow.median_mm_s]

    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    bars = ax.bar(names, vals, width=0.55, color=[BLUE, ORANGE, BLUE])
    bars[2].set_alpha(0.55)
    for name, v in zip(names, vals):
        ax.annotate(f"{v:.2f}", (name, v), xytext=(0, 4), textcoords="offset points",
                    ha="center", fontsize=8, color=MUTED)
    ax.axhline(vals[0], color=GRID, linewidth=1.0, zorder=0)
    ax.set_ylabel("median quantity of motion (mm/s)")
    ax.set_ylim(0, max(vals) * 1.35)
    ax.set_title("One body, three devices, one number", loc="left")
    ax.grid(axis="y")
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(HERE / "one-measure.png", bbox_inches="tight")
    plt.close(fig)
    spread = max(vals) / min(vals)
    print("one-measure.png  " + "  ".join(f"{n.splitlines()[0]} {v:.3f}"
                                          for n, v in zip(names, vals))
          + f"  spread {spread:.3f}x")


def figure_mocapgram() -> None:
    """A group of synthetic heads as a mocapgram, rows sorted, one marker jump removed.

    Eight heads from `examples.standstill` with different seeds share the sway, breath,
    heartbeat and the fidget at 210 s, and differ in their drift. One row is given a
    label swap, a 500 mm step for 30 s, so that `jump` has something to remove.
    """
    fs = 100.0
    heads = [standstill(fs=fs, seed=s) for s in range(1, 9)]
    heads[4] = heads[4].copy()
    swap = slice(int(120 * fs), int(150 * fs))
    heads[4][swap, 0] += 500.0
    order = np.argsort([mm.qom(h, fs, kind="position", unit="mm").median_mm_s for h in heads])
    rows = [heads[i] for i in order]
    g = mm.mocapgram(rows, fs, jump=80)
    img = np.where(np.isnan(g["image"]), 1.0, g["image"])
    n_rows, n_cols = img.shape[:2]

    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.imshow(img, aspect="auto", interpolation="nearest",
              extent=(0, n_cols * g["bin_s"], n_rows + 0.5, 0.5))
    ax.set_yticks(range(1, n_rows + 1))
    ax.set_ylabel("head, stillest at top")
    ax.set_xlabel("time (s)")
    ax.set_title(f"Eight synthetic heads, red x, green y, blue z; full colour at "
                 f"{g['scale']:.1f} mm from each centre", loc="left")
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)

    fig.tight_layout()
    fig.savefig(HERE / "mocapgram.png", bbox_inches="tight")
    plt.close(fig)
    print(f"mocapgram.png  scale {g['scale']:.2f} mm  jumps per row {g['jumps']}")


def figure_spectrum() -> None:
    """The spectrum `spectral_peak` reads, with the two search bands and the peaks it finds.

    The curve is the same detrended Welch estimate the function computes internally, on the
    vertical axis of `examples.worn_acceleration`; the dots are what `spectral_peak`
    returns in a respiratory and a cardiac band.
    """
    from scipy import signal

    fs, window_s = 100.0, 60.0
    z = mm.examples.worn_acceleration(fs=fs)[:, 2]
    f, p = signal.welch(signal.detrend(z), fs, nperseg=int(window_s * fs))
    bands = {"breathing band": ((0.1, 0.5), ORANGE), "cardiac band": ((0.7, 2.2), BLUE)}

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    keep = (f > 0.05) & (f <= 5.0)
    ax.plot(f[keep], p[keep], color=INK, linewidth=1.0)
    found = []
    for name, ((lo, hi), colour) in bands.items():
        ax.axvspan(lo, hi, color=colour, alpha=0.10, linewidth=0)
        r = mm.spectral_peak(z, fs, (lo, hi), window_s=window_s)
        if r["is_peak"]:
            ax.plot(r["freq"], np.interp(r["freq"], f, p), "o", color=colour, markersize=6)
            ax.annotate(f"{name}: peak at {r['freq']:.2f} Hz", (r["freq"], np.interp(r["freq"], f, p)),
                        xytext=(6, 4), textcoords="offset points", fontsize=8, color=colour)
        found.append(f"{name} {r['freq']:.3f} Hz (excess {r['excess']:.1f})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("power ((m/s²)²/Hz)")
    ax.set_title("Vertical acceleration of a synthetic standing body, 60 s Welch windows",
                 loc="left")
    ax.grid(axis="y", which="major")
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(HERE / "spectrum-peaks.png", bbox_inches="tight")
    plt.close(fig)
    print("spectrum-peaks.png  " + "; ".join(found))


def figure_dfa() -> None:
    """Fluctuation against window size for three reference noises and a synthetic speed.

    White, pink and Brownian noise are seeded and built here; the speed is the band-limited
    speed of `examples.standstill`. Every curve and every exponent is `dynamics.dfa`.
    """
    fs, n = 100.0, 36000
    rng = np.random.default_rng(5)
    white = rng.standard_normal(n)
    spectrum = np.fft.rfft(rng.standard_normal(n))
    freq = np.fft.rfftfreq(n)
    freq[0] = freq[1]
    pink = np.fft.irfft(spectrum / np.sqrt(freq), n)
    brown = np.cumsum(rng.standard_normal(n))
    speed = mm.qom(standstill(fs=fs), fs, kind="position", unit="mm").speed

    series = [("white noise", white, GREY), ("pink noise", pink, MUTED),
              ("Brownian motion", brown, INK), ("synthetic head speed", speed, BLUE)]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    printed = []
    for name, x, colour in series:
        d = mm.dynamics.dfa(x, fs=fs, min_scale_s=0.1)
        F = d["F"] / d["F"][0]
        ax.plot(d["scales"] / fs, F, marker="o", markersize=3, color=colour,
                linewidth=2.0 if colour == BLUE else 1.2,
                label=f"{name}, α = {d['alpha']:.2f}")
        printed.append(f"{name} {d['alpha']:.3f}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("window length (s)")
    ax.set_ylabel("fluctuation, relative to the shortest window")
    ax.set_title("The slope is α; a bent curve has no single slope", loc="left")
    ax.legend(loc="upper left")
    ax.grid(which="major")
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(HERE / "dfa-scaling.png", bbox_inches="tight")
    plt.close(fig)
    print("dfa-scaling.png  " + "  ".join(printed))


def figure_align() -> None:
    """Two synthetic devices that see the same heart, put on one clock.

    One heart rate wanders slowly (seeded). Device A samples a pulse at 75 Hz from 0 s;
    device B samples the same pulse at 100 Hz, with its own noise, and is switched on
    40 s later. `instantaneous_rate` tracks each, `search_lag` finds the offset, and
    `apply_lag` moves B onto A's clock as the guide shows.
    """
    from scipy.ndimage import gaussian_filter1d

    rng = np.random.default_rng(3)
    grid = np.arange(0.0, 700.0, 0.1)
    bpm = 72.0 + gaussian_filter1d(rng.standard_normal(len(grid)), 150) * 250.0

    def device(fs: float, start_s: float, seed: int) -> np.ndarray:
        t = np.arange(start_s, start_s + 600.0, 1 / fs)
        phase = 2 * np.pi * np.cumsum(np.interp(t, grid, bpm) / 60.0) / fs
        return np.sin(phase) + 0.5 * np.random.default_rng(seed).standard_normal(len(t))

    t1, hr1 = mm.instantaneous_rate(device(75.0, 0.0, 1), 75.0)
    t2, hr2 = mm.instantaneous_rate(device(100.0, 40.0, 2), 100.0)
    r = mm.search_lag(t1, hr1, t2, hr2, max_lag_s=300)
    t2_aligned = mm.apply_lag(t2, -r["lag_s"])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 4.2), sharex=True, sharey=True)
    for ax, tb, title in [(ax1, t2, "Each device on its own clock"),
                          (ax2, t2_aligned, f"After apply_lag(t2, −lag_s), lag_s = "
                                            f"{r['lag_s']:.0f} s, r = {r['r']:.2f}")]:
        ax.plot(t1, hr1, color=BLUE, linewidth=1.4, label="device A, 75 Hz")
        ax.plot(tb, hr2, color=ORANGE, linewidth=1.4, label="device B, 100 Hz")
        ax.set_title(title, loc="left")
        ax.set_ylabel("heart rate (bpm)")
        ax.grid(axis="y")
        ax.set_axisbelow(True)
    ax1.legend(loc="lower left", ncol=2)
    ax2.set_xlabel("time (s)")

    fig.tight_layout()
    fig.savefig(HERE / "align-heart-rate.png", bbox_inches="tight")
    plt.close(fig)
    print(f"align-heart-rate.png  {r}")


def figure_equivalence() -> None:
    """The four verdicts of `tost_paired`, each on seeded synthetic paired samples.

    The samples are chosen so that each lands in a different verdict; the interval, the
    bound and the verdict printed beside each are what the function returns.
    """
    bound = 0.5
    cases = [  # (true mean difference, spread, number of pairs, seed)
        (1.0, 0.6, 40, 21),
        (0.02, 0.5, 80, 22),
        (0.2, 0.5, 400, 23),
        (0.15, 1.0, 10, 24),
    ]
    results = []
    for mean, sd, n, seed in cases:
        rng = np.random.default_rng(seed)
        a = 3.0 + rng.normal(0.0, 1.0, n)
        b = a + rng.normal(mean, sd, n)
        results.append(mm.tost_paired(a, b, bound=bound))
    verdicts = [r["verdict"] for r in results]
    if sorted(verdicts) != sorted(["effect", "equivalent", "trivial", "inconclusive"]):
        raise RuntimeError(f"the cases no longer give the four verdicts: {verdicts}")

    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    ax.axvspan(-bound, bound, color=BLUE, alpha=0.08, linewidth=0)
    ax.axvline(0.0, color=GRID, linewidth=1.0)
    for x in (-bound, bound):
        ax.axvline(x, color=BLUE, linewidth=1.0, linestyle="--")
    y = np.arange(len(results))[::-1]
    for yi, r in zip(y, results):
        ax.plot([r["ci_low"], r["ci_high"]], [yi, yi], color=INK, linewidth=2.0)
        ax.plot(r["mean_difference"], yi, "o", color=ORANGE, markersize=5)
    ax.set_yticks(y, [f"{r['verdict']}  (n = {r['n']})" for r in results])
    ax.set_xlabel("mean difference with its 90% interval (mm/s)")
    ax.set_title(f"tost_paired against a bound of ±{bound} mm/s (shaded)", loc="left")
    ax.set_ylim(-0.6, len(results) - 0.4)
    ax.grid(axis="x")
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(HERE / "equivalence-outcomes.png", bbox_inches="tight")
    plt.close(fig)
    print("equivalence-outcomes.png  " + "  ".join(
        f"{r['verdict']} [{r['ci_low']:.3f}, {r['ci_high']:.3f}] n={r['n']}" for r in results))


def figure_settling() -> None:
    """How much `settling_time` trims from a recording that does not start or end still.

    The synthetic head of `examples.standstill`, with a decaying 0.8 Hz motion over the
    first 15 s (someone settling into place) and 1 Hz steps over the last 8 s (someone
    walking off) added.
    """
    fs = 100.0
    xyz = standstill(fs=fs)
    t = np.arange(len(xyz)) / fs
    head = t < 15.0
    xyz[head, 0] += 300.0 * (1 - t[head] / 15.0) ** 2 * np.sin(2 * np.pi * 0.8 * t[head])
    tail = t > t[-1] - 8.0
    into = t[tail] - (t[-1] - 8.0)
    xyz[tail, 1] += 30.0 * np.sin(2 * np.pi * 1.0 * into) * np.minimum(1.0, into / 2.0)

    speed = mm.speed_from_position(xyz, fs, unit="mm")
    trim_head, trim_tail = mm.validate.settling_time(speed, fs)
    findings = mm.validate.edge_motion(speed, fs)

    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.plot(t, speed, color=BLUE, linewidth=0.4)
    if trim_head:
        ax.axvspan(0, trim_head, color=ORANGE, alpha=0.18, linewidth=0)
    if trim_tail:
        ax.axvspan(t[-1] - trim_tail, t[-1], color=ORANGE, alpha=0.18, linewidth=0)
    ax.set_yscale("log")
    ax.set_xlim(0, t[-1])
    ax.set_xlabel("time (s)")
    ax.set_ylabel("speed (mm/s, log scale)")
    ax.set_title(f"settling_time: trim {trim_head:.0f} s from the start and "
                 f"{trim_tail:.0f} s from the end (shaded)", loc="left")
    ax.grid(axis="y")
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(HERE / "settling-trim.png", bbox_inches="tight")
    plt.close(fig)
    print(f"settling-trim.png  head {trim_head} s  tail {trim_tail} s  "
          + "  ".join(f.message for f in findings))


if __name__ == "__main__":
    figure_qom()
    figure_rolloff()
    figure_zero_triplets()
    figure_one_measure()
    figure_mocapgram()
    figure_spectrum()
    figure_dfa()
    figure_align()
    figure_equivalence()
    figure_settling()
