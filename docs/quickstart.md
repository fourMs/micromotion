# Getting started

From installing the package to a first quantity of motion, then the steps most analyses need next:
reading a file, an accelerometer, a table across datasets, binning and alignment.

## Install

```bash
pip install micromotion
```

Python 3.10 or newer, with numpy, scipy and pandas. There is no computer-vision or audio stack
to install. One function, `intraclass_correlation`, needs statsmodels; install it with
`pip install "micromotion[mixed]"`.

## A first run with the bundled examples

This example needs no data file. The examples further down open recordings that are not shipped
with the package.

```python
import micromotion as mm

rec = mm.examples.standstill_record()          # a synthetic head marker, 6 minutes at 100 Hz
result = mm.qom(rec.data, rec.fs, kind=rec.kind, unit=rec.unit)
print(round(result.median_mm_s, 2))            # 2.29
```

`mm.examples` holds synthetic recordings built from components whose frequencies are known:
postural sway near 0.3 Hz, breathing at 0.25, heartbeat at 1.2, a slow drift below the band and
one 3 s fidget. `worn_acceleration()` returns the acceleration a body-worn sensor
would report for the same motion, so the accelerometer path below runs without a sensor.

They show what the package does to a signal and are useless as evidence about bodies. Nothing
concluded from them is a finding about micromotion.

## Quantity of motion from a motion-capture file

```python
rec = mm.read("mocap_data/A0001.tsv")
head = rec.marker("P01")                       # (n_samples, 3), gaps already NaN
result = mm.qom(head, rec.fs, kind="position", unit=rec.unit)
print(result.median_mm_s, result.mean_mm_s)
```

`QomResult` carries the two summaries, the full `speed` series, the rate it was computed at,
the number of samples, and `edge_samples`, which is how many samples at each end the filter
transient reaches into.

!!! warning "Do not name a local variable `mm`"

    The conventional alias collides with two common variable names: a mean, and a value
    in millimetres. Binding either at module level silently replaces the package for the rest
    of the file, and nothing fails until something later reaches for `mm.` and gets a float.
    This has happened twice in the source corpus. One script opened with
    `mm, ss, nn = msd(...)`, and another named a NaN mask `mm`. In both cases the error
    surfaced far from its cause.

`read` identifies the layout from the file's contents, not its extension, because in
this corpus the extension lies: the balance-board files are named `.tsv` and are in fact
space-delimited and headerless.

Always select a marker by name. In one collection, 6 files break the documented marker order,
and reading positionally mis-assigns all six.

## From an accelerometer

```python
rec = mm.read("accelerometer_data/subject_01.tsv")
mm.qom(rec.data, rec.fs, kind="acceleration", unit=rec.unit).median_mm_s
```

The reader records the unit, so passing `rec.unit` is safer than typing it. A wrong unit scales
a phone quantity of motion by 9.80665, the factor between g and m/s².

## Comparing across datasets

```python
y = mm.to_rate(rec.data, rec.fs, mm.HARMONISED_RATE)   # 100 Hz, downsample only
mm.qom(y, mm.HARMONISED_RATE, kind="acceleration", unit=rec.unit)
```

`to_rate` raises an error where it would have to upsample. Use `mm.COMMON_RATE`, which is 20 Hz, only when a
natively-20 Hz collection has to be included, and say that the table is the lossy view. See
[Sampling rates](rates.md).

## Binning, and the edges

```python
bins = result.binned(5.0)
usable = bins[bins.edge == "ok"]
```

`binned` returns a DataFrame with `time_s`, `qom_mm_s`, `n_samples` and `edge`. The final bin
is usually partial, and the first and last carry filter transients. Both are flagged and kept,
so that the caller decides. Including the partial bin once inflated a published
series three- to fourteenfold.

![Band-limited speed of a synthetic head marker, with the median, the mean, and the same series in 5 s bins](img/qom-standstill.png)

The figure is `result.binned(5.0)` on the bundled example from the first run above. The grey bins
at each end are the ones flagged as filter transients.

## Putting two recordings on one clock

```python
t1, hr1 = mm.instantaneous_rate(haemoglobin, 75.0)          # cardiac band, beats per minute
t2, hr2 = mm.instantaneous_rate(chest_accel_magnitude, 100.0)
r = mm.search_lag(t1, hr1, t2, hr2, max_lag_s=300)
# r == {'lag_s': 126.0, 'r': 0.632, 'n_overlap': 174, 'confident': True}
```

Two devices that share no clock can still be aligned if both carry the same physiological
rhythm. Always check `confident`. See the `xcorr_lag` entry in the [API reference](api.md) for
why a sharp-looking correlation peak is not evidence.

The lag is positive when a shared event comes later on the second series' clock than on the
first one's. Here each feature of the heart rate is 126 s later on the chest accelerometer's
clock, so the accelerometer was switched on 126 s before the haemoglobin recording.
`mm.apply_lag(t2, -r["lag_s"])` puts the second series on the first one's clock.

![Heart-rate tracks of two synthetic devices, first each on its own clock and then with the second moved onto the first one's clock by apply_lag, where the two tracks coincide](img/align-heart-rate.png)

The figure is `mm.instantaneous_rate`, `mm.search_lag` and `mm.apply_lag(t2, -r["lag_s"])` on two
synthetic devices that sample the same wandering pulse, one at 75 Hz and one at 100 Hz with its own
noise, the second switched on 40 s after the first, so `search_lag` returns -40 s. The steps in each track are the frequency
resolution of the sliding Welch estimate.
