# Working with other packages

This page says which fourMs package to reach for when your data include video, sound or music as
well as motion, and how to pass results between them. Use it when an analysis needs more than one
data type.

## The intended shape

The fourMs packages divide by signal domain, and the dependency arrow points from the heavy
packages to the light ones:

| Package | Owns | Weight |
|---|---|---|
| `musicalgestures` (MGT) | video in, visual features out | ~282 MB — opencv, librosa, numba, scikit-image; ffmpeg binary |
| `ambiscape` | spatial audio in, soundscape features out | numpy, scipy, soundfile, matplotlib |
| `musiscape` | music corpora, fingerprints, similarity | + librosa, ambiscape |
| `micromotion` | motion time series: mocap, IMU, force plate | numpy, scipy, pandas |

`micromotion` depends on none of them, deliberately. Analysing accelerometer data should not
require a computer-vision stack, and the arrow that makes sense runs the other way, with MGT
depending on this package.

MGT already crosses one such boundary. MGT's `_soundscape.py` consumes
ambiscape's output and adapts it at the seam, and ambiscape never imports MGT.

## What to reach for ambiscape for

ambiscape owns the sound side of a sound–motion study, and its outputs are per-second tables that
join straight onto a micromotion series on a shared clock. In this corpus it supplied the whole
soundscape layer: the feature pass, the `mechanical` / `anthropophony` / `geophony` / `tonality`
domain indices, `enf` for mains hum, `speechgate` for a privacy check, and `taxonomy` for Schafer
and Schaeffer figures. Docs: <https://fourms.github.io/ambiscape/>, and its
[interop page](https://fourms.github.io/ambiscape/interop/) is the mirror of this one.

**Two hazards live at that join, both met in this corpus.**

*Simultaneous recordings do not share a clock.* Devices started separately drift,
and a phone app that suspends loses time from its timeline without leaving a gap, as
[formats](formats.md) describes for Physics Toolbox. Align on a physical event present in both
signals, such
as a tap that registers in the accelerometer and the microphone at once. An acoustic clap will not
do it, since it leaves nothing in an accelerometer.

*A null between data types is worth little without a positive control.* Before concluding that a body does
not track its surroundings, check that the same statistic detects something it should. Correlating
two environmental channels against each other is the cheap version of that check. If sound and light track each
other and the body tracks neither, the null is about the body and not about the pipeline.

!!! warning "Overlap with MGT, and a measured disagreement"
    MGT contains `band_limited_qom`, `accel_to_speed`, `read_qtm_tsv`, `cop_sway_metrics` and
    `respiration_rate`. Their docstrings credit the same source studies as this package, and
    they were copied into MGT from here, so this package is not matching someone else's prior
    art. Both packages are published, so the overlap is a published one.

    `band_limited_qom` band-limits the *position* and not the speed derived from it.
    Differentiation amplifies the high end, so the velocity carries energy above the stated
    upper edge and nothing removes it. Decomposed on a 200 Hz optical recording at a matched
    band:

    | recipe | mean speed | |
    |---|---|---|
    | first difference, no second band-pass | 3.1475 mm/s | what `band_limited_qom` does |
    | central difference, no second band-pass | 3.1490 | +0.05 %, so the differentiation rule is not the cause |
    | first difference, second band-pass | 2.9743 | −5.50 %, which is the whole of it |
    | central difference, second band-pass | 2.9754 | what `qom` and `speed_from_position` do |

    The gap is therefore 5.5%, and almost all of it comes from the second band-pass, not
    the differentiation rule. `micromotion.qom` is the one that respects its stated band.
    `band_limited_qom` is kept unchanged, in both packages, so that figures already computed
    with it keep reproducing. State which package and which function produced any number
    reported.

    One disagreement is unresolved. `balance.axial_rayleigh`, absorbed from MGT, returns
    R = 0.9985 where `circular.rayleigh_axial` returns 0.9222 on the same bimodal input. Only
    the latter matches the textbook resultant length of the doubled angles.

## MGT: video motion into micromotion

MGT's released `motiondata()` returns a *file path*, not an array:

```python
import pandas as pd, musicalgestures as mg

path = mg.MgVideo("dance.mp4").motiondata(data_format="csv")   # -> str
df = pd.read_csv(path)
arr = df[["ComX", "ComY"]].to_numpy()      # (n_samples, 2)
fs = 1000.0 / df.Time.diff().median()      # Time is in milliseconds
```

Three points apply.

Use the CSV, not the TSV or TXT. Those write `Qom` with an integer format, so values
normalised to 0–1 truncate to zero.

The `Qom` column is divided by its own maximum, so it is dimensionless and not comparable
between recordings. The centroid columns are normalised to frame width and height. For a
physical speed, feed the centroid columns to `micromotion.qom` with `kind="position"`. The units
are then frame fractions, not millimetres, so scale them first or treat the result as relative.

Prefer `MgVideo.fps` over recovering the rate from `Time`, which is rounded to integer
milliseconds and loses precision at rates like 29.97.

## ambiscape: soundscape features alongside motion

ambiscape emits a `dict[str, np.ndarray]` in an `.npz`, on four fixed time bases:

| Vector | Rate | Contents |
|---|---|---|
| `t_hi` | 50 Hz | `env_hi` |
| `t_fast` | 8 Hz | `fast_db`, `fast_dba` |
| `t` | 1 Hz | `rms_w`, `centroid`, `az`, `el`, `diffuse`, octave bands |
| `min_t` | 1/60 Hz | `minspec` |

Times are absolute seconds from session midnight and are not monotonic across overlapping
takes. Levels are uncalibrated dBFS, not SPL.

To relate a soundscape to a body, downsample both to a common rate and align:

```python
F = np.load("features.npz")
lag = mm.search_lag(F["t"], F["rms_w"], t_motion, qom_1hz, max_lag_s=300)
```

ambiscape computes no quantity of motion and explicitly defers video analysis to MGT, so
the two packages do not overlap.

## musiscape and respy

`musiscape` emits only per-track scalars, since it time-averages its per-frame features away
before writing `features.json`. There is nothing to interoperate with.

`respy` is a personal package by a RITMO colleague, outside the fourMs family, with a single
release in 2023. It emits a time-indexed `pandas.DataFrame` and infers its sampling rate from the index
with a `round()`, which mis-reads genuine 12.5 or 62.5 Hz recordings. Its published metadata
declares no dependencies, so `pip install respy` installs nothing and fails on import. Adapt
it at the boundary where it is needed:

```python
fs = 1.0 / np.mean(np.diff(df.index))     # do not round
```

`micromotion.detect_breaths` covers the common case without the dependency.

## Outside the fourMs family

Two packages in the wider toolbox landscape meet this one at a DataFrame. [Kinetics Toolkit](https://kineticstoolkit.uqam.ca/) keeps data, time and events in a `TimeSeries` with `to_dataframe` and `from_dataframe`. Read a C3D there, convert, and hand the frame to this package's functions. [mopipe](https://github.com/au-imclab/mopipe) composes motion-capture processing as typed nodes over pandas. A function from this package can be wrapped as one node, since all functions here take and return arrays or frames and hold no state.
