"""
DIN 45 452 — VTA Analyser (core engine)
════════════════════════════════════════════════════════════════════════════
Measures Vertical Tracking Angle (VTA) using the DIN 45 452 Part II test
record bands A8-A14 (370 Hz + 630 Hz tones, 1 kHz sum IM product).

Ported from din_45452_vta_analyzer_R7.py -- includes:
  - zero-padded FFT analysis for finer frequency resolution (capped in
    length so long recordings do not exhaust memory)
  - ONE fixed 370 Hz reference per channel (median of the per-band levels,
    measured on active band audio only -- never across the silent gaps or
    across bands) used as the denominator for every band's IM ratio,
    eliminating per-band window-length variance
  - levels measured as total spectral energy inside the search window
    (AMP_METHOD = 'energy'), which is immune to wow/flutter smearing of the
    line. Set AMP_METHOD = 'peak' (or analyse(amp_method='peak')) for the
    old bin-maximum behaviour of R7/R8.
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
AMP_METHOD          = 'energy' # 'energy' (smear-immune) or 'peak' (bin maximum, as R7/R8)
MAX_FFT             = 2**24    # cap on padded FFT length (memory guard, ~16.8 M points)


# ─────────────────────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _pad_len(n: int, zero_pad: int, max_fft: int = MAX_FFT) -> int:
    """Zero-padded FFT length: an integer multiple (1..zero_pad) of the
    signal length, reduced only when the padded size would exceed max_fft.
    Long (full-file) inputs already have very fine bin spacing, so padding
    them 4x only costs memory (GBs on a long recording). Integer multiples
    keep the original FFT bin grid as a subset, so results stay comparable."""
    k = max(1, min(zero_pad, max_fft // max(n, 1)))
    return int(n * k)


def peak_centroid(segment: np.ndarray, fc: float, bw: float, fs: float,
                   zero_pad: int = ZERO_PAD) -> float:
    """
    Spectral amplitude at fc using zero-padded FFT + -3 dB centroid
    refinement, in dBFS. Ported from R7.
    """
    N     = len(segment)
    pad   = _pad_len(N, zero_pad)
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


def band_level_energy(segment: np.ndarray, fc: float, bw: float, fs: float,
                      zero_pad: int = ZERO_PAD) -> float:
    """
    Level of the component near fc in dBFS, from the TOTAL spectral energy
    inside +-bw/2 (Parseval), expressed in the same units as peak_centroid()
    (identical for a pure steady tone).

    Unlike a bin-maximum, this does not depend on how wow/flutter smears the
    line (a smeared line is lower and wider but carries the same energy) nor
    on where the tone falls between FFT bins, so band-to-band and
    tone-to-product comparisons are not biased by speed instability.
    """
    N     = len(segment)
    pad   = _pad_len(N, zero_pad)
    k     = pad / N                                   # effective padding factor
    spec  = np.abs(np.fft.rfft(segment * np.hanning(N), n=pad)) * 2 / N
    freqs = np.fft.rfftfreq(pad, 1.0 / fs)
    mask  = (freqs >= fc - bw / 2) & (freqs <= fc + bw / 2)
    if not np.any(mask):
        return -120.0
    # Hann window: sum(spec^2) over the line = peak^2 * ENBW(1.5 bins) * k
    amp = np.sqrt((2.0 / (3.0 * k)) * np.sum(spec[mask] ** 2))
    return float(20 * np.log10(amp + 1e-12))


def find_actual_freq(audio: np.ndarray, fs: float, f_nom: float,
                     search_pct: float = 0.05, nfft: int = 2**20) -> float:
    """
    Find the actual tone frequency near f_nom (corrects turntable speed).

    Uses an averaged power spectrum (Welch-style, Hann, 50 % overlap) built
    from chunks of at most `nfft` samples, summed over all channels, followed
    by a -3 dB centroid refinement of the peak. Memory use is a few MB
    regardless of file length (a single FFT over a multi-minute, high-rate
    file needs GBs), and summing channel POWER means tones in anti-phase
    between L and R (vertical modulation) cannot cancel.
    """
    a = audio if audio.ndim == 2 else audio[:, None]
    N = a.shape[0]
    nfft = int(min(nfft, 2 ** int(np.floor(np.log2(max(N, 1024))))))
    if N < nfft:                                   # very short input
        nfft = N
    bw    = f_nom * search_pct * 2
    freqs = np.fft.rfftfreq(nfft, 1.0 / fs)
    mask  = (freqs >= f_nom - bw / 2) & (freqs <= f_nom + bw / 2)
    if not np.any(mask):
        return f_nom
    win, hop = np.hanning(nfft), max(nfft // 2, 1)

    power, n_chunks = np.zeros(int(mask.sum())), 0
    for start in range(0, max(N - nfft, 0) + 1, hop):
        for ch in range(a.shape[1]):
            seg = a[start:start + nfft, ch].astype(np.float64) * win
            power += np.abs(np.fft.rfft(seg)[mask]) ** 2
        n_chunks += 1
    spec = np.sqrt(power / max(n_chunks, 1))       # RMS amplitude spectrum
    fsel = freqs[mask]

    idx0     = int(np.argmax(spec))
    peak_amp = spec[idx0]
    if peak_amp <= 0:
        return float(fsel[idx0])

    threshold = peak_amp * 10 ** (-3.0 / 20)
    lo, hi = idx0, idx0
    while lo > 0 and spec[lo - 1] >= threshold:
        lo -= 1
    while hi < len(spec) - 1 and spec[hi + 1] >= threshold:
        hi += 1
    weights = spec[lo:hi + 1]
    w_sum   = weights.sum()
    if w_sum > 0:
        return float(np.dot(fsel[lo:hi + 1], weights) / w_sum)
    return float(fsel[idx0])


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

# ─────────────────────────────────────────────────────────────────────────────
#  FIND THE TEST-RECORD PARTS IN A FILE (any tone pair, any pause between them)
# ─────────────────────────────────────────────────────────────────────────────

def _band_tones(sfh, fs, t0, t1, skip_edges, span=8.0):
    """The two test tones of a band, from the spectrum of its middle: the strongest line and the strongest line
    more than 20 % away from it, both well above the noise. Returns (f_low, f_high, strength dB) or None."""
    n_avail = int((t1 - t0 - 2 * skip_edges) * fs)
    n = int(min(span * fs, n_avail))
    if n < int(fs):
        return None
    a = int(0.5 * (t0 + t1) * fs) - n // 2
    sfh.seek(max(a, 0))
    x = sfh.read(n, dtype='float32', always_2d=True)
    nfft = 1 << int(np.ceil(np.log2(len(x))))
    w = np.hanning(len(x)).astype(np.float32)
    p = np.zeros(nfft // 2 + 1)
    for c in range(x.shape[1]):
        p += np.abs(np.fft.rfft(x[:, c] * w, nfft)) ** 2            # summed over channels (anti-phase works too)
    fr = np.fft.rfftfreq(nfft, 1.0 / fs)
    ok = (fr > 150.0) & (fr < min(0.45 * fs, 12000.0))
    noise = float(np.median(p[ok])) + 1e-30
    i1 = int(np.argmax(np.where(ok, p, 0.0)))
    f1 = float(fr[i1])
    far = ok & (np.abs(fr - f1) > 0.2 * f1)
    i2 = int(np.argmax(np.where(far, p, 0.0)))
    f2 = float(fr[i2])
    strength = 10 * np.log10(min(p[i1], p[i2]) / noise)
    if strength < 25.0 or not (1.2 < max(f1, f2) / min(f1, f2) < 2.6):
        return None
    return min(f1, f2), max(f1, f2), float(strength)


def _part_name(f_sum):
    """Readable name: the DIN part if the sum is 1 or 5 kHz, else the nearest round sum."""
    std = {1000.0: "Part II, 1 kHz", 5000.0: "Part I, 5 kHz"}
    for fz, nm in std.items():
        if abs(f_sum / fz - 1.0) < 0.06:
            return nm
    return f"{f_sum / 1000:.2g} kHz sum"


# ── RIAA ──────────────────────────────────────────────────────────────────
def riaa_playback_gain(f):
    """Magnitude of the RIAA playback (de-emphasis) curve, 1.0 at 1 kHz (time constants 3180/318/75 us)."""
    def mag(x):
        w = 2 * np.pi * np.asarray(x, dtype=float)
        return np.sqrt(1 + (w * 318e-6) ** 2) / (np.sqrt(1 + (w * 3180e-6) ** 2) * np.sqrt(1 + (w * 75e-6) ** 2))
    return mag(f) / mag(1000.0)


def inverse_riaa_filter(data, fs, ntaps=16385):
    """Undo RIAA playback equalisation (apply the RIAA record pre-emphasis) so that a recording made through a
    phono preamp becomes the flat cartridge signal. Linear-phase FIR, exact magnitude, delay compensated.
    `data` is (samples, channels) float32; it is filtered in place block by block."""
    nfft = 1 << 16
    fgrid = np.fft.rfftfreq(nfft, 1.0 / fs)
    h = np.fft.irfft(1.0 / riaa_playback_gain(fgrid), nfft)
    h = np.roll(h, ntaps // 2)[:ntaps] * np.hanning(ntaps)
    half = ntaps // 2
    step = nfft - ntaps + 1
    H = np.fft.rfft(h, nfft)
    n = data.shape[0]
    for ch in range(data.shape[1]):
        x = data[:, ch].astype(np.float64)
        y = np.zeros(n + ntaps - 1)
        for i in range(0, n, step):
            seg = x[i:i + step]
            y[i:i + len(seg) + ntaps - 1] += np.fft.irfft(np.fft.rfft(seg, nfft) * H, nfft)[:len(seg) + ntaps - 1]
        data[:, ch] = y[half:half + n]
        del x, y
    return data



def find_parts(audio_path_or_buffer,
               band_thresh_db=DEFAULT_BAND_THRESH_DB,
               min_band_duration=DEFAULT_MIN_BAND_DURATION,
               skip_edges=DEFAULT_SKIP_EDGES,
               n_expected=7,
               log=None) -> list:
    """Find the groups of two-tone bands in a recording, however long the pauses between them. The bands are found
    by level, the two tones of each band are read from its spectrum, and consecutive bands with the same tone pair
    (low tone within 6 %) form one part. Reads the file in pieces (little memory).
    Returns a list in file order of dict(name, f_low_nom, f_high_nom, f_sum, bands=[(t0, t1), ...]); the nominal
    tones are the measured medians, so a turntable speed error does not matter."""
    def _log(m):
        if log is not None:
            log(m)

    with sf.SoundFile(audio_path_or_buffer) as sfh:
        fs = sfh.samplerate
        win = 0.5
        wn = int(fs * win)
        rms_chunks, peak = [], 0.0
        sfh.seek(0)
        while True:
            blk = sfh.read(wn * 120, dtype='float32', always_2d=True)
            if len(blk) < wn:
                break
            env = np.max(np.abs(blk), axis=1)
            peak = max(peak, float(env.max()))
            nw = len(env) // wn
            rms_chunks.append(np.sqrt(np.mean(env[:nw * wn].reshape(nw, wn).astype(np.float64) ** 2, axis=1)))
        if not rms_chunks:
            return []
        rms = np.concatenate(rms_chunks) / (peak + 1e-12)          # same normalisation as analyse()
        level_db = 20 * np.log10(rms + 1e-12)

        def _bands_above(thr):
            out, start = [], None
            for i, a in enumerate(list(level_db > thr) + [False]):
                if a and start is None:
                    start = i
                elif not a and start is not None:
                    t0, t1 = start * win, i * win
                    if t1 - t0 >= min_band_duration:
                        out.append((t0, t1))
                    start = None
            return out

        bands = _bands_above(band_thresh_db)
        if len(bands) < 4:
            # The pauses between the bands may be noisier than the threshold (rumble, hum, a hot preamp).
            # Then put the threshold half-way between the quiet and the loud windows of this file.
            lo_p, hi_p = np.percentile(level_db, 10), np.percentile(level_db, 90)
            if hi_p - lo_p > 8.0:
                thr = 0.5 * (lo_p + hi_p)
                alt = _bands_above(thr)
                if len(alt) > len(bands):
                    _log(f"Fixed threshold {band_thresh_db:.0f} dBFS found {len(bands)} band(s); "
                         f"using an adaptive threshold of {thr:.1f} dBFS (quiet {lo_p:.1f}, loud {hi_p:.1f} dB)")
                    bands = alt
        _log(f"Found {len(bands)} bands in the file")
        tones = []
        for (t0, t1) in bands:
            tn = _band_tones(sfh, fs, t0, t1, skip_edges)
            tones.append(tn)
            _log(f"  band {t0:7.1f}-{t1:7.1f} s: " + (f"tones {tn[0]:.0f} + {tn[1]:.0f} Hz ({tn[2]:.0f} dB over noise)"
                                                      if tn else "no two-tone signal"))
    runs, cur = [], None
    for b, tn in zip(bands, tones):
        if tn is None:
            cur = None
            continue
        if cur is None or abs(tn[0] / cur['_f0'] - 1.0) > 0.06:
            cur = dict(_f0=tn[0], _lo=[], _hi=[], bands=[])
            runs.append(cur)
        cur['_lo'].append(tn[0])
        cur['_hi'].append(tn[1])
        cur['bands'].append(b)
    parts = []
    for r in runs:
        lo, hi = float(np.median(r['_lo'])), float(np.median(r['_hi']))
        parts.append(dict(name=_part_name(lo + hi), f_low_nom=lo, f_high_nom=hi, f_sum=lo + hi, bands=r['bands']))
        if len(r['bands']) != n_expected:
            _log(f"{parts[-1]['name']}: {len(r['bands'])} bands (expected {n_expected})")
    return parts


# ── Phase null (1 kHz track) ───────────────────────────────────────────────
def _phase_peak(x, fs, f0, w, nf):
    """Frequency of the spectral line of x nearest f0 (+-3 %), by parabolic interpolation of the log spectrum."""
    X = np.abs(np.fft.rfft(x * w, nf))
    fr = np.fft.rfftfreq(nf, 1.0 / fs)
    m = (fr > 0.97 * f0) & (fr < 1.03 * f0)
    i = int(np.argmax(np.where(m, X, 0.0)))
    if i < 1 or i >= len(X) - 1:
        return float(fr[i])
    a, b, c = np.log(X[i - 1:i + 2] + 1e-30)
    den = a - 2 * b + c
    d = 0.5 * (a - c) / den if abs(den) > 1e-12 else 0.0
    return float(fr[i] + d * (fr[1] - fr[0]))


def _phase_line(x, fs, f, w, t):
    """Complex amplitude of x at frequency f, time origin at the centre of the window."""
    return np.sum(x * w * np.exp(-2j * np.pi * f * t))


def _zero_crossing(angles, v, ref):
    """Angle where v changes sign, linear between the two bands; with several crossings the one nearest ref."""
    idx = np.where(((v[:-1] < 0) & (v[1:] >= 0)) | ((v[:-1] > 0) & (v[1:] <= 0)))[0]
    if len(idx) == 0:
        return None
    zs = [angles[i] - v[i] * (angles[i + 1] - angles[i]) / (v[i + 1] - v[i]) for i in idx]
    return float(zs[int(np.argmin([abs(z - ref) for z in zs]))])


def _axis_deg(r):
    """Direction (degrees, in the complex plane) of the straight line that the band values r follow."""
    p = np.c_[np.real(r), np.imag(r)]
    p = p - p.mean(axis=0)
    d = np.linalg.svd(p, full_matrices=False)[2][0]
    return float(np.degrees(np.arctan2(d[1], d[0])))


def _oriented_projection(r, axis_deg):
    """Component of r along the axis, orientated so that it increases with band angle; and the component across it."""
    z = np.asarray(r) * np.exp(-1j * np.radians(axis_deg))
    if np.real(z[-1]) < np.real(z[0]):
        z = -z
    return np.real(z), np.imag(z)


def phase_null(data, fs, bands, angles, f_low, f_high, win_s=1.0, n_boot=300, seed=1):
    """Null of the vertical (L-R) signal from the PHASE of the f1+f2 sum product ("phase null").
    The VTA mismatch part of the sum product changes sign at the null; the part due to SRA and tracing does not.
    The sum product is measured relative to the two tones (complex, in windows of win_s), averaged per band,
    and the direction along which the band values move with the band angle is found from the data itself
    (so the phase response of the recording chain drops out). The null is where the component along that
    direction crosses zero. Meant for the low (1 kHz sum) track, where the SRA term is small.
    bands: list of (first sample, last sample) per band. Returns dict(ok=..., ...)."""
    if data.shape[1] < 2:
        return dict(ok=False, reason="needs a stereo (L and R) recording")
    n_win = int(win_s * fs)
    t = (np.arange(n_win) - (n_win - 1) / 2.0) / fs
    w = np.hanning(n_win)
    nf = 1 << int(np.ceil(np.log2(4 * n_win)))
    per_band = []
    for (s0, s1) in bands:
        v = 0.5 * (data[s0:s1, 0].astype(np.float64) - data[s0:s1, 1].astype(np.float64))
        rr = []
        for i0 in range(0, len(v) - n_win + 1, n_win):
            seg = v[i0:i0 + n_win]
            f1 = _phase_peak(seg, fs, f_low, w, nf)
            f2 = _phase_peak(seg, fs, f_high, w, nf)
            x1 = _phase_line(seg, fs, f1, w, t)
            x2 = _phase_line(seg, fs, f2, w, t)
            xs = _phase_line(seg, fs, f1 + f2, w, t)
            if abs(x1) < 1e-12 or abs(x2) < 1e-12:
                continue
            rr.append(xs * np.conj(x1) * np.conj(x2) / (abs(x1) ** 2 * abs(x2)))
        if len(rr) < 3:
            return dict(ok=False, reason="a band is too short for the phase measurement")
        per_band.append(np.array(rr))
    angles = np.asarray(angles, dtype=float)
    r = np.array([b.mean() for b in per_band])
    ax = _axis_deg(r)
    vta_part, other_part = _oriented_projection(r, ax)
    ref = float(angles[int(np.argmin(np.abs(r)))])
    null = _zero_crossing(angles, vta_part, ref)
    if null is None:
        return dict(ok=False, reason="the VTA part of the sum product does not change sign within the bands")
    rng = np.random.default_rng(seed)
    zs = []
    for _ in range(n_boot):
        rb = np.array([b[rng.integers(0, len(b), len(b))].mean() for b in per_band])
        a_b = _axis_deg(rb)
        z = _zero_crossing(angles, _oriented_projection(rb, a_b)[0], null)
        if z is not None:
            zs.append(z)
    sd = float(np.std(zs)) if len(zs) > 20 else float('nan')
    return dict(ok=True, null=float(null), sd=sd, axis=float(ax), vta_part=100.0 * vta_part,
                other_part=100.0 * other_part, n_windows=int(sum(len(b) for b in per_band)))


def analyse(audio_path_or_buffer,
            band_angles=None,
            f_low_nom=DEFAULT_F_LOW_NOM,
            f_high_nom=DEFAULT_F_HIGH_NOM,
            band_thresh_db=DEFAULT_BAND_THRESH_DB,
            min_band_duration=DEFAULT_MIN_BAND_DURATION,
            skip_edges=DEFAULT_SKIP_EDGES,
            channel=DEFAULT_CHANNEL,
            amp_method=AMP_METHOD,
            log=None,
            band_times=None,
            riaa=False) -> dict:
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
    data, fs = sf.read(audio_path_or_buffer, always_2d=True, dtype='float32')
    n_ch     = data.shape[1]
    if riaa:
        inverse_riaa_filter(data, fs)
    data    /= (max(float(data.max()), -float(data.min())) + 1e-12)   # in place, no copy

    _log("Recording type: RIAA-equalised, inverse RIAA applied" if riaa else "Recording type: flat")
    _log(f"Sample rate: {fs} Hz")
    _log(f"Duration   : {data.shape[0]/fs:.1f} s")
    _log(f"Channels   : {n_ch}")

    # ── Detect actual tone frequencies (corrects turntable speed error) ────
    mix = np.empty(data.shape[0], dtype=np.float32)       # envelope for band detection,
    for i in range(0, data.shape[0], 2 ** 22):            # built in chunks (no full-size temp)
        np.max(np.abs(data[i:i + 2 ** 22]), axis=1, out=mix[i:i + 2 ** 22])
    f_low  = find_actual_freq(data, fs, f_low_nom)
    f_high = find_actual_freq(data, fs, f_high_nom)
    f_sum  = f_low + f_high
    speed_err = (f_low / f_low_nom - 1) * 100

    _log(f"Tone frequencies (actual/nominal): "
         f"{f_low:.1f}/{f_low_nom:.0f} Hz, {f_high:.1f}/{f_high_nom:.0f} Hz")
    _log(f"Sum (IM) frequency: {f_sum:.1f} Hz")
    _log(f"Speed error: {speed_err:+.2f}%")

    # ── Detect bands ─────────────────────────────────────────────────────
    if band_times is not None:                            # bands given (e.g. one part of a two-part file)
        bands = [(float(a), float(b)) for a, b in band_times]
        _log(f"Using {len(bands)} given bands (expected {len(band_angles)})")
    else:
        bands = detect_bands(mix, fs, band_thresh_db, min_band_duration)
        _log(f"Detected {len(bands)} bands (expected {len(band_angles)})")

    if len(bands) != len(band_angles):
        warnings.warn(
            f"Found {len(bands)} bands but {len(band_angles)} angles defined. "
            f"Check threshold/angles settings. Proceeding with "
            f"{min(len(bands), len(band_angles))} bands.",
            UserWarning)

    n_bands = min(len(bands), len(band_angles))

    # Search windows are centred on the ACTUAL tone / sum frequencies found
    # above. Their width must also hold the line as smeared by wow/flutter,
    # which grows in proportion to frequency (5 kHz is smeared ~5x wider
    # than 1 kHz), so it scales with frequency: 2 % of f, never below the
    # original 25 / 30 Hz.
    BW_TONE = max(25.0, 0.02 * f_low)
    BW_SUM  = max(30.0, 0.02 * f_sum)
    level   = band_level_energy if amp_method == 'energy' else peak_centroid
    _log(f"Amplitude method: {amp_method}  (search windows: tones {BW_TONE:.0f} Hz, sum {BW_SUM:.0f} Hz)")

    # ── Pass 1: measure 370 Hz and 1 kHz levels inside each active band ────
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

            row[f'f370_{ch_name}'] = level(seg, f_low, BW_TONE, fs)
            row[f'f1k_{ch_name}']  = level(seg, f_sum, BW_SUM,  fs)

        results.append(row)

    if not results:
        raise RuntimeError("No valid bands found - check audio file and settings.")

    # ── Pass 2: one fixed 370 Hz reference per channel ─────────────────────
    # The test tone is cut at constant velocity in every band, so a single
    # reference is used as the denominator for all bands (a per-band
    # denominator would inject its own measurement noise into the IM curve
    # and into the A/(A+B) interpolation).
    # It is measured on the ACTIVE band audio only (never across the silent
    # gaps or across bands, where the tone phase is unrelated) and combined
    # with a median of the linear amplitudes, so one odd band cannot skew it.
    ref_db = {}
    for ch_name in ('L', 'R'):
        lin = np.array([10 ** (r[f'f370_{ch_name}'] / 20) for r in results])
        ref_db[ch_name] = float(20 * np.log10(np.median(lin)))
        spread = float(20 * np.log10(lin.max() / lin.min()))
        _log(f"370 Hz reference {ch_name}: {ref_db[ch_name]:.2f} dBFS "
             f"(median of {len(lin)} bands, band-to-band spread {spread:.2f} dB)")

    for row in results:
        for ch_name in ('L', 'R'):
            row[f'rel_{ch_name}'] = row[f'f1k_{ch_name}'] - ref_db[ch_name]
        row['rel_avg'] = (row['rel_L'] + row['rel_R']) / 2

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

    # ── Phase null (only on the low, 1 kHz sum track) ──────────────────────
    if f_sum < 2200.0:
        try:
            _bs = [(int((r['t0'] + skip_edges) * fs), int((r['t1'] - skip_edges) * fs)) for r in results]
            phase = phase_null(data, fs, _bs, angles, f_low, f_high)
        except Exception as e:                              # never let the extra method break the main result
            phase = dict(ok=False, reason=f"phase method failed: {e}")
    else:
        phase = dict(ok=False, reason="only used on the 1 kHz track (at 5 kHz the SRA term is too large to separate)")
    if phase['ok']:
        _log(f"Phase null     : {phase['null']:.2f} deg (+-{phase['sd']:.2f}, axis {phase['axis']:.0f} deg)")
    else:
        _log(f"Phase null     : not available ({phase['reason']})")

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
        'phase':        phase,
    }
