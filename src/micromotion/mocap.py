"""
Motion-capture I/O and cross-modality utilities.

Pure numpy/scipy helpers ported from the "still standing" and
Westney-comparisons studies:

* :func:`read_qtm_tsv` -- a single robust reader for Qualisys Track Manager
  (QTM) TSV exports, consolidating the four/five near-duplicate loaders that
  were copy-pasted across the study scripts.
* :func:`compare_modality_envelopes` -- resample two motion envelopes onto a
  common per-second grid and correlate them (e.g. video-pose vs mocap
  validation).
* :func:`dominant_frequency` -- the dominant spectral peak of a signal within
  a band, via Welch.
* :func:`mocapgram` -- positions through time as colour, the three axes as red,
  green and blue about each marker's own centre.

.. note::
   :func:`compare_modality_envelopes` deliberately takes *precomputed* 1-D
   motion envelopes rather than computing quantity-of-motion internally, so
   this module stays independent of the QoM machinery. The natural producer
   of such envelopes is ``musicalgestures._qom.band_limited_qom`` followed by
   a per-second binning (``envelope`` / ``bin_series``), arriving in a
   sibling PR.

Source: still standing study and Westney-comparisons study (Jensenius).
"""

import warnings

import numpy as np

from .spectral import _floor_spectrum, _warn_band_floor, is_band_floor


def read_qtm_tsv(path):
    """
    Read a Qualisys Track Manager (QTM) TSV motion-capture export.

    Consolidates the several near-duplicate loaders used across the studies
    into one robust reader. It locates the ``MARKER_NAMES`` header row to
    recover marker labels, autodetects where the numeric data block starts
    (the first row whose first field parses as a float), drops a trailing
    all-empty column produced by a trailing tab, converts exact-zero XYZ
    triples (Qualisys gap fills) to ``NaN``, and falls back from UTF-8 to
    latin-1 encoding. When a ``FREQUENCY`` header field is present the frame
    rate is returned as well.

    Source: still standing study and Westney-comparisons study (Jensenius) --
    unifies the ``load_qtm`` variants in the balance/dynamics/circular/
    spatial-range reports and the latin-1 variant in ``compare_mp_mocap``.

    Args:
        path (str): Path to the ``.tsv`` file.

    Returns:
        tuple: ``(marker_names, data, fs)`` where ``marker_names`` is a list
            of ``M`` strings (empty if no header was found), ``data`` is a
            float array of shape ``(T, M, 3)`` with gaps as ``NaN``, and
            ``fs`` is the frame rate in Hz or ``None`` if not derivable from
            the header.
    """
    import io

    def _read_lines(enc):
        with io.open(path, encoding=enc) as fh:
            return fh.readlines()

    try:
        lines = _read_lines("utf-8")
    except (UnicodeDecodeError, UnicodeError):
        lines = _read_lines("latin-1")

    marker_names = []
    fs = None
    data_start = None
    for i, ln in enumerate(lines):
        parts = ln.rstrip("\n").split("\t")
        key = parts[0].strip().upper()
        if key == "MARKER_NAMES":
            marker_names = [p.strip() for p in parts[1:] if p.strip()]
            continue
        if key == "FREQUENCY" and len(parts) > 1:
            try:
                fs = float(parts[1])
            except ValueError:
                pass
            continue
        # first row whose leading field is numeric marks the data block
        try:
            float(parts[0])
            data_start = i
            break
        except ValueError:
            continue

    if data_start is None:
        raise ValueError(f"No numeric data block found in {path!r}")

    rows = []
    for ln in lines[data_start:]:
        parts = ln.rstrip("\n").split("\t")
        try:
            rows.append([float(p) for p in parts if p != ""])
        except ValueError:
            continue
    if not rows:
        raise ValueError(f"No parseable data rows in {path!r}")

    ncol = min(len(r) for r in rows)
    arr = np.array([r[:ncol] for r in rows], dtype=float)

    # A QTM data row may carry a leading time/frame column(s); the marker
    # block is the trailing 3*M columns. Prefer the marker count from the
    # header; otherwise infer the largest multiple of 3.
    if marker_names:
        M = len(marker_names)
    else:
        M = ncol // 3
    offset = arr.shape[1] - 3 * M
    if offset < 0:
        # header lists more markers than columns present; fall back
        M = arr.shape[1] // 3
        offset = arr.shape[1] - 3 * M
        marker_names = marker_names[:M]
    block = arr[:, offset:offset + 3 * M]
    data = block.reshape(block.shape[0], M, 3)

    # exact-zero triples are Qualisys gap fills -> NaN
    gap = np.all(data == 0, axis=2)
    data[gap] = np.nan

    return marker_names, data, fs


def dominant_frequency(x, fs, band=(0.3, 4.0)):
    """
    Dominant frequency of a signal within a band, via a Welch spectrum.

    Returns the frequency of the largest Welch power-spectral-density peak
    inside ``band`` -- e.g. the dominant oscillation rate of a body-part
    speed or vertical-position signal.

    A bare maximum, and it stays one, because published figures were computed
    with it. It now warns when the band holds no peak at all, by
    :func:`~micromotion.spectral.is_band_floor`, and returns the value
    unchanged. Take that warning seriously on position and speed signals, whose
    spectra fall steeply: on synthetic 1/f series with nothing in a 0.7-2.2 Hz
    band this returns a median 1.07 times the lower edge and lands exactly on
    that edge on none of forty of them, so an audit looking for values that sit
    on a band boundary would not have found one. Use
    :func:`~micromotion.spectral.spectral_peak` where a NaN is preferable to a
    number, and :func:`~micromotion.spectral.band_edge_sweep` to test an
    estimate that has already been computed.

    Source: Westney-comparisons study (Jensenius), extended motion-feature
    analysis (motion dominant frequency of vertical trunk position).

    Args:
        x (np.ndarray): 1-D input signal.
        fs (float): Sampling rate in Hz.
        band (tuple, optional): ``(low, high)`` search band in Hz. Defaults
            to ``(0.3, 4.0)``.

    Returns:
        float: The dominant frequency in Hz, or ``nan`` if the band is empty.
    """
    from scipy.signal import welch

    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 8:
        return np.nan
    lo, hi = band
    f, P = welch(x - x.mean(), fs, nperseg=min(2048, len(x)))
    mask = (f >= lo) & (f <= hi)
    if not mask.any():
        return np.nan
    out = float(f[mask][np.argmax(P[mask])])
    if is_band_floor(*_floor_spectrum(x, fs, (lo, hi)), (lo, hi)):
        _warn_band_floor("dominant_frequency()", out, (lo, hi))
    return out


def compare_modality_envelopes(env_a, env_b, fs_a, fs_b):
    """
    Correlate two motion envelopes after resampling to a common grid.

    Resamples both 1-D envelopes onto a shared one-sample-per-second grid
    (by averaging within each second), truncates to the common length, and
    returns the Pearson correlation -- the video-vs-mocap (or view-vs-view)
    agreement measure. Both inputs are treated as already-computed motion
    envelopes (e.g. per-frame band-limited quantity-of-motion), keeping this
    function decoupled from the QoM computation itself. The per-second binning
    uses an integer-rounded step, so non-integer frame rates (e.g. 29.97 fps)
    drift slightly over long signals; this function is intended for validation
    rather than precise alignment.

    Source: still standing / Westney-comparisons study (Jensenius),
    MediaPipe-vs-mocap validation (``compare_mp_mocap``).

    Args:
        env_a (np.ndarray): First 1-D motion envelope.
        env_b (np.ndarray): Second 1-D motion envelope.
        fs_a (float): Sampling rate of ``env_a`` in Hz.
        fs_b (float): Sampling rate of ``env_b`` in Hz.

    Returns:
        dict: ``{"r", "n"}`` where ``r`` is the Pearson correlation of the
            two per-second envelopes and ``n`` the number of common seconds
            (``r`` is ``nan`` if fewer than three overlapping seconds or if
            either resampled envelope is constant).
    """
    def _per_second(env, fs):
        env = np.asarray(env, dtype=float)
        nsec = int(len(env) / fs)
        if nsec < 1:
            return np.array([])
        step = int(round(fs))
        step = max(step, 1)
        return np.array([np.nanmean(env[i * step:(i + 1) * step])
                         for i in range(nsec)])

    a = _per_second(env_a, fs_a)
    b = _per_second(env_b, fs_b)
    n = min(len(a), len(b))
    if n < 3:
        return dict(r=np.nan, n=n)
    a = a[:n]
    b = b[:n]
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or a[ok].std() == 0 or b[ok].std() == 0:
        return dict(r=np.nan, n=int(ok.sum()))
    r = float(np.corrcoef(a[ok], b[ok])[0, 1])
    return dict(r=r, n=int(ok.sum()))


def mocapgram(positions, fs, *, bin_s=1.0, scale=None, jump=None, vertical=2):
    """
    Positions through time as colour: one row per marker, the three axes as red, green and blue.

    A mocapgram is to motion capture what a motiongram is to video: the whole recording in one
    picture, with time along. Each marker is centred on its own median place, averaged in columns of
    ``bin_s`` seconds, and its three coordinates become the red, green and blue of a pixel. Mid-grey
    (0.5) is the marker at its centre and full colour (0 or 1) is ``scale`` away from it, the same
    distance on all three axes, so a colour is a place and the channels can be compared: a body that
    sways front to back and hardly moves vertically gives a picture in two colours.

    The positions are taken as they are. Filter them first if you want a band and not the drift.

    Args:
        positions (array (n, 3), or a sequence of such arrays): One marker, or one per row of the picture. The rows may differ in length; a shorter row is
            padded with NaN. The unit is whatever the file holds, and ``scale`` and ``jump`` are in it.
        fs (float, or a sequence with one rate per row): Sampling rate in Hz.
        bin_s (float): Seconds per column. The default of one second suits recordings of minutes.
        scale (float, optional): The distance from the centre drawn as full colour. By default the 95th percentile of the
            absolute horizontal position about the centre, over all rows, so that the two horizontal
            axes fill the colour range and the vertical one is drawn on their scale. It is returned.
        jump (float, optional): A step larger than this between two columns is read as a marker jump, a label passing to
            another marker or a person walking off, and not as motion. The longest stretch between such
            steps is kept and centred again; the rest of the row is NaN. By default nothing is removed,
            and a jump then saturates the row. For a head in millimetres and one-second columns, 80 is
            far above what a standing or swaying person does.
        vertical (int): The index of the vertical axis, which the default scale leaves out. Qualisys exports are
            Z-up, hence 2.

    Returns:
        dict: ``image``: array (rows, columns, 3) of values from 0 to 1, NaN where there is no data, ready
            for ``matplotlib.pyplot.imshow`` (which draws NaN as transparent; set it to 1 for white).
            ``scale``: the distance drawn as full colour. ``bin_s``: seconds per column. ``jumps``: the
            number of jumps found in each row.

    Raises:
        ValueError: If an array is not (n, 3), if a row is shorter than one column, if the number of rates does
            not match the number of rows, or if no scale is given and the horizontal positions do not
            vary, so that there is nothing to set it from.

    Examples:
        >>> import numpy as np
        >>> import micromotion as mm
        >>> pos = np.zeros((2000, 3)); pos[1500:, 0] = 10.0     # 20 s at 100 Hz, a step along x
        >>> out = mm.mocapgram(pos, 100.0, scale=10.0)
        >>> out["image"].shape
        (1, 20, 3)
        >>> out["image"][0][-1].tolist()                          # red at full colour, the others at rest
        [1.0, 0.5, 0.5]
    """
    single = isinstance(positions, np.ndarray) and positions.ndim == 2
    rows = [positions] if single else list(positions)
    rates = [float(fs)] * len(rows) if np.isscalar(fs) else [float(f) for f in fs]
    if len(rates) != len(rows):
        raise ValueError(f"mocapgram: {len(rows)} rows of positions and {len(rates)} sampling rates.")
    binned, jumps = [], []
    for p, rate in zip(rows, rates):
        p = np.asarray(p, dtype=float)
        if p.ndim != 2 or p.shape[1] != 3:
            raise ValueError(f"mocapgram: positions must be (n, 3) arrays, got shape {p.shape}.")
        w = int(round(bin_s * rate))
        n = len(p) // w if w > 0 else 0
        if n < 1:
            raise ValueError(f"mocapgram: a row of {len(p)} samples at {rate} Hz is shorter than one "
                             f"column of {bin_s} s.")
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            b = np.nanmean((p - np.nanmedian(p, axis=0))[:n * w].reshape(n, w, 3), axis=1)
        k = 0
        if jump is not None and n > 1:
            step = np.linalg.norm(np.diff(b, axis=0), axis=1)
            cuts = [0] + [int(i) + 1 for i in np.flatnonzero(step > jump)] + [n]
            k = len(cuts) - 2
            if k:
                lo, hi = max(zip(cuts[:-1], cuts[1:]), key=lambda ab: ab[1] - ab[0])
                kept = b[lo:hi] - np.nanmedian(b[lo:hi], axis=0)
                b = np.full_like(b, np.nan)
                b[lo:hi] = kept
        binned.append(b)
        jumps.append(k)
    xyz = np.full((len(binned), max(len(b) for b in binned), 3), np.nan)
    for i, b in enumerate(binned):
        xyz[i, :len(b)] = b
    if scale is None:
        horizontal = np.abs(xyz[..., [a for a in range(3) if a != vertical]])
        horizontal = horizontal[np.isfinite(horizontal)]
        scale = float(np.percentile(horizontal, 95)) if horizontal.size else 0.0
        if not scale > 0:
            raise ValueError("mocapgram: the horizontal positions do not vary, so there is no scale to "
                             "read from them; pass scale=.")
    image = np.clip(0.5 + xyz / (2.0 * float(scale)), 0.0, 1.0)
    return {"image": image, "scale": float(scale), "bin_s": float(bin_s), "jumps": jumps}
