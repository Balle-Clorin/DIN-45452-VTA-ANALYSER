"""
DIN 45 452 — VTA Analyser (core engine)
════════════════════════════════════════════════════════════════════════════
Measures Vertical Tracking Angle (VTA) using the DIN 45 452 Part II test
record bands A8-A14 (370 Hz + 630 Hz tones, 1 kHz sum IM product).

Ported from din_45452_vta_analyzer_R7.py — includes:
  - zero-padded FFT peak finding for finer frequency resolution
  - global (full-file) 370 Hz reference used as the actual denominator
    for every band's IM ratio, eliminating per-band scalloping/window-
    length variance
"""

import numpy as np
import soundfile as sf
import warnings


# ─────────────────────────────────────────────────────────────────────────────
#  DEFAULT SETTINGS (overridable via analyse() kwargs)
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_BAND_ANGLES = [6, 10, 14, 18, 22, 26, 30]   # degrees, DIN 45 452 Part II
DEFAULT_F_LOW_NOM   = 361.0     # Hz -- matches R7
DEFAULT_F_HIGH_NOM  = 633.0     # Hz -- matches R7
DEFAULT_BAND_THRESH_DB    = -35.0
DEFAULT_MIN_BAND_DURATION = 3.0
DEFAULT_SKIP_EDGES  = 0.5
DEFAULT_CHANNEL     = 'both'   # 'L', 'R', or 'both'
ZERO_PAD            = 4        # zero-padding factor for FFT resolution


# ─────────────────────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def peak_centroid(segment: np.ndarray, fc: float, bw: float, fs: float,
                   zero_pad: int = ZERO_PAD) -> float:
    """
    Spectral amplitude at fc using zero-padded FFT + -3 dB centroid
    refinement, in dBFS. Ported from R7.
    """
    N     = len(segment)
    pad   = int(N * zero_pad)
    win   = np.hanning(N)
    spec  = np.abs(np.fft.rfft(segment * win, n=pad)) * 2 / N
    freqs = np.fft.rfftfreq(pad, 1.0 / fs)

    mask = (freqs >= fc - bw / 2) & (freqs <= fc + bw / 2)
    if not np.any(mask):
        return -120.0

    idx0     = int(np.nonzero(mask)[0][np.argmax(spec[mask])])
    peak_amp = spec[idx0]
    if peak_amp <= 0:
        return -120.0

    return float(20 * np.log10(peak_amp + 1e-12))


# Kept as an alias so any external code importing `peak_db` still works.
peak_db = peak_centroid


def find_actual_freq(audio: np.ndarray, fs: float, f_nom: float,
                      search_pct: float = 0.05,
                      zero_pad: int = ZERO_PAD) -> float:
    """
    Find actual peak frequency near f_nom using zero-padded FFT +
    -3 dB centroid refinement (corrects for turntable speed error).
    """
    N     = len(audio)
    pad   = int(N * zero_pad)
    bw    = f_nom * search_pct * 2
    spec  = np.abs(np.fft.rfft(audio * np.hanning(N), n=pad))
    freqs = np.fft.rfftfreq(pad, 1.0 / fs)

    mask = (freqs >= f_nom - bw / 2) & (freqs <= f_nom + bw / 2)
    if not np.any(mask):
        return f_nom

    idx0     = int(np.nonzero(mask)[0][np.argmax(spec[mask])])
    peak_amp = spec[idx0]
    if peak_amp <= 0:
        return float(freqs[idx0])

    threshold = peak_amp * 10 ** (-3.0 / 20)
    lo, hi = idx0, idx0
    while lo > 0 and spec[lo - 1] >= threshold:
        lo -= 1
    while hi < len(spec) - 1 and spec[hi + 1] >= threshold:
        hi += 1

    weights = spec[lo:hi + 1]
    w_sum   = weights.sum()
    if w_sum > 0:
        return float(np.dot(freqs[lo:hi + 1], weights) / w_sum)
    return float(freqs[idx0])


def detect_bands(audio: np.ndarray, fs: float,
                  thresh_db: float, min_dur: float,
                  win: float = 0.5) -> list:
    """Return list of (t_start, t_end) tuples for active signal bands."""
    win_samples = int(fs * win)
    n_wins      = len(audio) // win_samples
    rms         = [np.sqrt(np.mean(audio[i*win_samples:(i+1)*win_samples]**2))
                   for i in range(n_wins)]
    rms_db      = 20 * np.log10(np.array(rms) + 1e-12)
    active      = rms_db > thresh_db

    bands   = []
    in_band = False
    start   = 0
    for i, a in enumerate(active):
        if a and not in_band:
            start   = i
            in_band = True
        elif not a and in_band:
            t0 = start * win
            t1 = i * win
            if t1 - t0 >= min_dur:
                bands.append((t0, t1))
            in_band = False
    if in_band:
        t0 = start * win
        t1 = n_wins * win
        if t1 - t0 >= min_dur:
            bands.append((t0, t1))
    return bands


def parabolic_minimum(x: np.ndarray, y: np.ndarray, n_points: int = 3) -> tuple:
    """Fit a parabola to the n_points lowest values; return (x_min, coeffs)."""
    idx    = np.argsort(y)[:n_points]
    x_fit  = x[idx]
    y_fit  = y[idx]
    coeffs = np.polyfit(x_fit, y_fit, 2)
    if coeffs[0] <= 0:
        return float(x[np.argmin(y)]), coeffs
    x_min = float(-coeffs[1] / (2 * coeffs[0]))
    return x_min, coeffs


def parabola_curve(x: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    return np.polyval(coeffs, x)


def din_interpolate_vta(angles: np.ndarray, levels_pct: np.ndarray) -> tuple:
    """
    Official DIN 45 452 interpolation formula, applied to LINEAR PERCENT
    values (not dB):

        Spurwinkel = delta_A  +-  4 deg x (A / (A + B))

    Returns (vta_din, delta_A, delta_B, level_A, level_B, sign_str).
    """
    min_idx = int(np.argmin(levels_pct))
    delta_A = float(angles[min_idx])
    level_A = float(levels_pct[min_idx])

    candidates = []
    if min_idx > 0:
        candidates.append((min_idx - 1, float(levels_pct[min_idx - 1])))
    if min_idx < len(levels_pct) - 1:
        candidates.append((min_idx + 1, float(levels_pct[min_idx + 1])))

    if not candidates:
        return delta_A, delta_A, delta_A, level_A, level_A, '\u00b1'

    b_idx, level_B = min(candidates, key=lambda c: c[1])
    delta_B = float(angles[b_idx])

    A, B = level_A, level_B

    if delta_A > delta_B:
        sign, sign_str = -1, '\u2212'
    else:
        sign, sign_str = +1, '+'

    vta_din = delta_A + sign * 4.0 * (A / (A + B))
    return vta_din, delta_A, delta_B, level_A, level_B, sign_str


def db_to_pct(db_arr: np.ndarray) -> np.ndarray:
    """Linear percent (voltage ratio x 100) from a dB value."""
    return 10.0 ** (db_arr / 20.0) * 100.0


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

def analyse(audio_path_or_buffer,
            band_angles=None,
            f_low_nom=DEFAULT_F_LOW_NOM,
            f_high_nom=DEFAULT_F_HIGH_NOM,
            band_thresh_db=DEFAULT_BAND_THRESH_DB,
            min_band_duration=DEFAULT_MIN_BAND_DURATION,
            skip_edges=DEFAULT_SKIP_EDGES,
            channel=DEFAULT_CHANNEL,
            log=None) -> dict:
    """
    Load WAV (path or file-like/buffer), detect bands, measure IM, and
    return a results dict. `log`, if given, is a callable(str) used instead
    of print().
    """
    def _log(msg):
        if log is not None:
            log(msg)

    band_angles = list(band_angles) if band_angles is not None else list(DEFAULT_BAND_ANGLES)

    # ── Load ──────────────────────────────────────────────────────────────
    data, fs = sf.read(audio_path_or_buffer, always_2d=True)
    n_ch     = data.shape[1]
    data     = data / (np.max(np.abs(data)) + 1e-12)

    _log(f"Sample rate: {fs} Hz")
    _log(f"Duration   : {data.shape[0]/fs:.1f} s")
    _log(f"Channels   : {n_ch}")

    # ── Detect actual tone frequencies (corrects turntable speed error) ────
    mix           = np.max(np.abs(data), axis=1)
    _mix_for_freq = np.mean(data, axis=1)
    f_low  = find_actual_freq(_mix_for_freq, fs, f_low_nom)
    f_high = find_actual_freq(_mix_for_freq, fs, f_high_nom)
    f_sum  = f_low + f_high
    speed_err = (f_low / f_low_nom - 1) * 100

    _log(f"Tone frequencies (actual/nominal): "
         f"{f_low:.1f}/{f_low_nom:.0f} Hz, {f_high:.1f}/{f_high_nom:.0f} Hz")
    _log(f"Sum (IM) frequency: {f_sum:.1f} Hz")
    _log(f"Speed error: {speed_err:+.2f}%")

    # ── Detect bands ─────────────────────────────────────────────────────
    bands = detect_bands(mix, fs, band_thresh_db, min_band_duration)
    _log(f"Detected {len(bands)} bands (expected {len(band_angles)})")

    if len(bands) != len(band_angles):
        warnings.warn(
            f"Found {len(bands)} bands but {len(band_angles)} angles defined. "
            f"Check threshold/angles settings. Proceeding with "
            f"{min(len(bands), len(band_angles))} bands.",
            UserWarning)

    n_bands = min(len(bands), len(band_angles))

    # ── Global 370 Hz reference — measured once from the full signal ──────
    BW_TONE = 25.0
    BW_SUM  = 30.0

    f370_ref_L = peak_centroid(data[:, 0], f_low, BW_TONE, fs)
    f370_ref_R = peak_centroid(data[:, min(1, n_ch - 1)], f_low, BW_TONE, fs)
    _log(f"Global 370 Hz reference (full file): "
         f"L={f370_ref_L:.2f} dBFS, R={f370_ref_R:.2f} dBFS")

    # ── Measure IM in each band, against the GLOBAL reference ─────────────
    results = []
    for i in range(n_bands):
        t0, t1 = bands[i]
        angle  = band_angles[i]
        s0     = int((t0 + skip_edges) * fs)
        s1     = int((t1 - skip_edges) * fs)
        if s1 - s0 < int(fs):
            continue

        row = {'angle': angle, 't0': t0, 't1': t1}

        for ch_idx, ch_name in enumerate(['L', 'R']):
            if ch_idx >= n_ch:
                seg = data[s0:s1, 0]
            else:
                seg = data[s0:s1, ch_idx]

            f370_ref = f370_ref_L if ch_name == 'L' else f370_ref_R
            f370     = peak_centroid(seg, f_low, BW_TONE, fs)   # diagnostic only
            f1k      = peak_centroid(seg, f_sum, BW_SUM,  fs)
            rel      = f1k - f370_ref   # IM re GLOBAL reference

            row[f'f370_{ch_name}'] = f370
            row[f'f1k_{ch_name}']  = f1k
            row[f'rel_{ch_name}']  = rel

        row['rel_avg'] = (row['rel_L'] + row['rel_R']) / 2
        results.append(row)

    if not results:
        raise RuntimeError("No valid bands found - check audio file and settings.")

    angles  = np.array([r['angle']   for r in results])
    rel_L   = np.array([r['rel_L']   for r in results])
    rel_R   = np.array([r['rel_R']   for r in results])
    rel_avg = np.array([r['rel_avg'] for r in results])

    rel_use = {'L': rel_L, 'R': rel_R}.get(channel, rel_avg)

    # ── Convert dB -> linear % for DIN interpolation and display ──────────
    pct_L   = db_to_pct(rel_L)
    pct_R   = db_to_pct(rel_R)
    pct_avg = db_to_pct(rel_avg)
    pct_use = {'L': pct_L, 'R': pct_R}.get(channel, pct_avg)

    min_idx  = int(np.argmin(pct_use))
    vta_band = int(angles[min_idx])
    vta_interp, fit_coeffs = parabolic_minimum(angles, pct_use, n_points=3)

    (vta_din, delta_A, delta_B,
     level_A, level_B, sign_str) = din_interpolate_vta(angles, pct_use)

    _log(f"Minimum band   : {vta_band} deg")
    _log(f"Parabolic VTA  : {vta_interp:.1f} deg")
    _log(f"DIN 45 452 VTA : {vta_din:.1f} deg")

    return {
        'results':      results,
        'angles':       angles,
        'rel_L':        pct_L,
        'rel_R':        pct_R,
        'rel_avg':      pct_avg,
        'rel_use':      pct_use,
        'vta_band':     vta_band,
        'vta_interp':   vta_interp,
        'fit_coeffs':   fit_coeffs,
        'vta_din':      vta_din,
        'din_delta_A':  delta_A,
        'din_delta_B':  delta_B,
        'din_level_A':  level_A,
        'din_level_B':  level_B,
        'din_sign_str': sign_str,
        'f_low':        f_low,
        'f_high':       f_high,
        'f_sum':        f_sum,
        'fs':           fs,
        'n_bands':      n_bands,
        'n_ch':         n_ch,
    }
