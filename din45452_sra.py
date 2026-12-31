# -*- coding: utf-8 -*-
"""
din45452_sra.py -- stylus rake angle (SRA) from the DIN 45 452 null angles at two frequencies.

The groove-model engine is the one of the Stylus SRA / VTA mismatch Emulator (REV35): a rigid line-contact
stylus (contact line length L along the 45 deg wall, ridge radius r) on a modulated 45/45 groove, with
playback SRA and VTA independent of the cut angles (exact tangent form).

What the model says about the DIN 45 452 null (vertical modulation, two tones f1 + f2, product f1 + f2):
  * VTA error  e : the stylus motion axis is tilted, a vertical excursion moves the stylus forward by
                   (tan VTA - tan cut VTA) x excursion.  Phase modulation, in QUADRATURE with the other terms,
                   proportional to e, independent of frequency.
  * SRA error  d : the contact line is tilted, forward skew w = L cos45 (tan SRA - tan cut SRA).  Acts like a
                   wider tracing ridge, IN PHASE with the tracing term, grows with frequency.
  * A cartridge fixes SRA = VTA + X, so turning the VTA also turns the SRA.  The in-phase term is smallest at
    the VTA where the SRA matches the cut SRA, and the null (minimum of the vector sum) is pulled towards
    that VTA, more at 5 kHz than at 1 kHz.  If the SRA is above the cut SRA the 5 kHz null lies at a lower
    VTA than the 1 kHz null.

Given the two measured null angles this module finds X (SRA minus VTA of the cartridge) and the cut VTA,
and from them the SRA at the null.  The cut SRA of the test record is an assumption (default 92 deg).

License: PolyForm Noncommercial License 1.0.0 -- noncommercial use only.
         https://polyformproject.org/licenses/noncommercial/1.0.0
Required Notice: Copyright 2026 Erik (https://github.com/Balle-Clorin)
"""
import numpy as np

C45 = float(np.cos(np.pi / 4))
CM = 10_000.0                       # 1 cm/s in um/s

# DIN 45 452 pairs (f1, f2): Part II sums to 1 kHz, Part I to 5 kHz.  Other sums use the same f2/f1 ratio.
PAIR_1K = (370.0, 630.0)
PAIR_5K = (1850.0, 3150.0)


# ----------------------------------------------------------------------------- engine (from the emulator)
def wall_fn(tones, vrec):
    ks = [2 * np.pi * f / vrec for f, _ in tones]
    As = [v / (2 * np.pi * f) for f, v in tones]

    def m(x):
        out = np.zeros_like(x)
        for k, A in zip(ks, As):
            out += A * np.sin(k * x)
        return out
    return m


def contact(xs, m, kappa, L, r, S, E, emax=2.4, chunk=256):
    S = 1 if kappa == 0 else S
    sig = np.linspace(-L / 2, L / 2, S)
    eta = np.linspace(-emax, emax, E)
    h = r - np.sqrt(r * r - eta ** 2)
    out = np.empty_like(xs)
    for i in range(0, len(xs), chunk):
        x = xs[i:i + chunk]
        v = m(x[:, None, None] + eta[None, None, :] + kappa * sig[None, :, None]) + h
        j = np.clip(np.argmin(v, axis=2), 1, E - 2)[..., None]
        v0 = np.take_along_axis(v, j, 2)[..., 0]
        vm = np.take_along_axis(v, j - 1, 2)[..., 0]
        vp = np.take_along_axis(v, j + 1, 2)[..., 0]
        den = vp + vm - 2 * v0
        ok = den > 1e-12
        vmin = np.where(ok, v0 - (vp - vm) ** 2 / (8 * np.where(ok, den, 1)), v0)
        out[i:i + chunk] = vmin.min(axis=1)
    return out


def exact_angle(err, cut_tilt):
    """tan(eff) = tan(cut_tilt + err) - tan(cut_tilt)  (cut_tilt: VTA, or SRA - 90 deg)."""
    return float(np.degrees(np.arctan(np.tan(np.radians(cut_tilt + err)) - np.tan(np.radians(cut_tilt)))))


# Groove radius of the DIN 45 452 test bands (mm) per band angle; peak velocity 3.8 cm/s on all tracks.
DIN_BAND_ANGLES = np.array([6.0, 10.0, 14.0, 18.0, 22.0, 26.0, 30.0])
DIN_RADIUS_5K = np.array([142.0, 140.0, 138.0, 135.0, 133.0, 131.0, 129.0])    # 5 kHz IMD track (outer)
DIN_RADIUS_1K = np.array([116.0, 114.0, 112.0, 110.0, 107.0, 105.0, 103.0])    # 1 kHz IMD track (inner)


def din_radius(f_sum, band_angle):
    """Groove radius [mm] of the test band with this band angle, for the 1 kHz track (sums below ~2.2 kHz)
    or the 5 kHz track (higher sums)."""
    tab = DIN_RADIUS_1K if f_sum < 2200.0 else DIN_RADIUS_5K
    return float(np.interp(band_angle, DIN_BAND_ANGLES, tab))



def im_percent(f1, f2, vta, sra, cut_vta, cut_sra=92.0, L=38.0, r=2.5, rad_mm=None, rpm=100.0 / 3.0,
               v_cms=3.8, N=None, S=17, E=41):
    """DIN IM = |f1+f2 product| / |f1 tone| in %, vertical (anti-phase) modulation, per wall peak velocity v_cms.
    The tones are snapped to a grid of 10 Hz (50 Hz above 2 kHz) so that the analysis window holds whole cycles."""
    if rad_mm is None:      # DIN test record: radius of this band (model frame: band angle = BAND_C0 - tilt)
        rad_mm = din_radius(f1 + f2, BAND_C0 - vta)
    vrec = 2 * np.pi * rad_mm * 1000.0 * rpm / 60.0
    g = 10.0 if f2 < 2000.0 else 50.0
    f1, f2 = g * round(f1 / g), g * round(f2 / g)
    T = 1.0 / g
    if N is None:
        N = max(2048, 1 << int(np.ceil(np.log2(16.0 * (f1 + f2) * T))))
    xc = vrec * T * np.arange(N) / N
    m = wall_fn(((f1, v_cms * CM), (f2, v_cms * CM)), vrec)            # vertical: both walls the same
    kap = C45 * np.tan(np.radians(exact_angle(sra - cut_sra, cut_sra - 90.0)))
    tv = np.tan(np.radians(exact_angle(vta - cut_vta, cut_vta)))
    shift = np.zeros(N)
    for _ in range(3 if tv != 0 else 1):
        p = contact(xc + shift, m, kap, L, r, S, E)               # both walls identical
        shift = tv * (C45 * 2.0 * p)
    s = np.abs(np.fft.rfft(p - p.mean())) / N * 2
    return 100.0 * s[int(round((f1 + f2) * T))] / s[int(round(f1 * T))]



# ----------------------------------------------------------------------------- distortion vs frequency (simulation)
def harmonic2_percent(f, vta, sra, cut_vta, cut_sra=92.0, L=38.0, r=2.5, rad_mm=120.0, rpm=100.0 / 3.0,
                      v_cms=3.8, S=17, E=41):
    """Second harmonic of a single vertically modulated tone: |2f| / |f| in %, same groove model as im_percent."""
    vrec = 2 * np.pi * rad_mm * 1000.0 * rpm / 60.0
    g = 10.0 if f < 1000.0 else 50.0
    f = g * round(f / g)
    T = 1.0 / g
    N = max(2048, 1 << int(np.ceil(np.log2(32.0 * f * T))))
    xc = vrec * T * np.arange(N) / N
    m = wall_fn(((f, v_cms * CM),), vrec)
    kap = C45 * np.tan(np.radians(exact_angle(sra - cut_sra, cut_sra - 90.0)))
    tv = np.tan(np.radians(exact_angle(vta - cut_vta, cut_vta)))
    shift = np.zeros(N)
    for _ in range(3 if tv != 0 else 1):
        p = contact(xc + shift, m, kap, L, r, S, E)
        shift = tv * (C45 * 2.0 * p)
    s = np.abs(np.fft.rfft(p - p.mean())) / N * 2
    return 100.0 * s[int(round(2 * f * T))] / s[int(round(f * T))]


SIM_MODES = {"vertical": "Vertical (L = \u2212R, DIN test record)",
             "right": "One channel only (stereo-like, right channel)",
             "lateral": "Mono lateral (L = R)"}


def _wall_paths(mode, tones, vta, sra, cut_vta, cut_sra, L, r, rad_mm, v_cms, g, nmul, S=17, E=41):
    """Stylus path of the right wall (what the right channel sees) for a vertical, single-channel or lateral groove.
    Both walls are solved together; VTA error couples them through the vertical stylus motion (none for lateral).
    Returns (spectrum of the right-channel path, N, T)."""
    vrec = 2 * np.pi * rad_mm * 1000.0 * (100.0 / 3.0) / 60.0
    T = 1.0 / g
    N = max(2048, 1 << int(np.ceil(np.log2(nmul * T * (2 * tones[0] if len(tones) == 1 else sum(tones))))))
    xc = vrec * T * np.arange(N) / N
    m = wall_fn(tuple((f, v_cms * CM) for f in tones), vrec)
    zero = lambda x: np.zeros_like(x)
    mR, mL = {"lateral": (m, lambda x: -m(x)), "vertical": (m, m), "right": (m, zero)}[mode]
    kap = C45 * np.tan(np.radians(exact_angle(sra - cut_sra, cut_sra - 90.0)))
    tv = np.tan(np.radians(exact_angle(vta - cut_vta, cut_vta)))
    pR = np.zeros(N)
    pL = np.zeros(N)
    for _ in range(3 if (tv != 0 and mode != "lateral") else 1):
        shift = tv * (C45 * (pR + pL))
        pR = contact(xc + shift, mR, kap, L, r, S, E)
        pL = pR if mode == "vertical" else contact(xc + shift, mL, kap, L, r, S, E)
    return np.abs(np.fft.rfft(pR - pR.mean())) / N * 2, T


def sim_distortion(mode, kind, f, vta, sra, cut_vta, cut_sra, L, r, rad_mm, v_cms, ratio=630.0 / 370.0):
    """kind 'hd2': 2nd harmonic of a tone f; 'imd': DIN product f1+f2 relative to f1 for the sum frequency f.
    Measured in the right channel, in %."""
    if kind == "hd2":
        g = 10.0 if f < 1000.0 else 50.0
        f = g * round(f / g)
        sp, T = _wall_paths(mode, (f,), vta, sra, cut_vta, cut_sra, L, r, rad_mm, v_cms, g, 32.0)
        return 100.0 * sp[int(round(2 * f * T))] / sp[int(round(f * T))]
    f1, f2 = scaled_pair(f, ratio)
    g = 10.0 if f2 < 2000.0 else 50.0
    f1, f2 = g * round(f1 / g), g * round(f2 / g)
    sp, T = _wall_paths(mode, (f1, f2), vta, sra, cut_vta, cut_sra, L, r, rad_mm, v_cms, g, 16.0)
    return 100.0 * sp[int(round((f1 + f2) * T))] / sp[int(round(f1 * T))]


def distortion_vs_frequency(vta_err, sra_err, freqs, cut_vta=15.0, cut_sra=91.0, L=38.0, r=2.5, rad_mm=120.0,
                            v_cms=3.8, ratio=630.0 / 370.0, mode="vertical"):
    """Distortion [%] against frequency for a given VTA error and SRA error (playback minus cut, degrees).
    freqs: tone frequencies for the 2nd harmonic AND the sum frequencies f1+f2 of the DIN pair (f2/f1 = ratio)
    for the intermodulation product f1+f2 (relative to f1).  Returns (hd2, imd) arrays."""
    vta, sra = cut_vta + vta_err, cut_sra + sra_err
    kw = dict(L=L, r=r, rad_mm=rad_mm, v_cms=v_cms)
    if mode != "vertical":
        hd2 = np.array([sim_distortion(mode, "hd2", f, vta, sra, cut_vta, cut_sra, L, r, rad_mm, v_cms) for f in freqs])
        imd = np.array([sim_distortion(mode, "imd", f, vta, sra, cut_vta, cut_sra, L, r, rad_mm, v_cms, ratio) for f in freqs])
        return hd2, imd
    hd2 = np.array([harmonic2_percent(f, vta, sra, cut_vta, cut_sra, **kw) for f in freqs])
    imd = np.array([im_percent(*scaled_pair(f, ratio), vta, sra, cut_vta, cut_sra, **kw) for f in freqs])
    return hd2, imd

# ----------------------------------------------------------------------------- null finder
def find_null(fun, guess, step=2.0, refine=2):
    """Angle of the minimum of fun(angle): parabola through IM^2 at 5 points, refined around the result."""
    x0 = float(guess)
    st = step
    for _ in range(refine):
        xs = x0 + st * np.arange(-2, 3)
        ys = np.array([fun(float(x)) for x in xs]) ** 2
        c = np.polyfit(xs - x0, ys, 2)
        x0 = x0 - c[1] / (2 * c[0]) if c[0] > 0 else float(xs[int(np.argmin(ys))])
        st *= 0.5
    return float(x0), float(fun(x0))


def null_angle(f1, f2, X, cut_vta, cut_sra=92.0, guess=None, **kw):
    """VTA null of the DIN band for a cartridge with SRA = VTA + X (X = None: SRA fixed at the cut SRA)."""
    sra_of = (lambda v: cut_sra) if X is None else (lambda v: v + X)
    return find_null(lambda v: im_percent(f1, f2, v, sra_of(v), cut_vta, cut_sra, **kw),
                     cut_vta if guess is None else guess)


def scaled_pair(f_sum, ratio=630.0 / 370.0):
    """A tone pair with the given sum frequency and f2/f1 ratio (default the DIN 370:630 ratio)."""
    f1 = f_sum / (1.0 + ratio)
    return f1, f1 * ratio


def null_vs_frequency(X, cut_vta, cut_sra=92.0, sums=(500, 1000, 2000, 3000, 5000, 7000, 10000), pairs=None,
                      ratio=630.0 / 370.0, **kw):
    """[(sum frequency, null VTA, residual IM %)] for the given X (None: SRA fixed at the cut SRA).
    pairs: {sum: (f1, f2)} for sums that have a measured tone pair; other sums use `ratio`."""
    pairs = pairs or {}
    out = []
    for fs in sums:
        a, b = pairs.get(fs) or scaled_pair(fs, ratio)
        n, y = null_angle(a, b, X, cut_vta, cut_sra, **kw)
        out.append((float(fs), n, y))
    return out


# ----------------------------------------------------------------------------- inversion
def solve_sra(null_1k, null_5k, cut_sra=92.0, cut_vta=None, pair_1k=PAIR_1K, pair_5k=PAIR_5K, iters=6, tol=0.03, **kw):
    """Cartridge X (= SRA - VTA) and cut VTA that reproduce the measured nulls.

    cut_vta given : ADVANCED, not offered in the apps. Only X is fitted, to the null SHIFT; the model nulls then
                    usually miss the measured absolute angles and ok is False. Leave it None.
    cut_vta None  : X and the cut VTA are both fitted (two nulls, two unknowns).
    Returns dict(X, cut_vta, sra_1k, sra_5k, sra_err_1k, sra_err_5k, n1, n5, ok, iterations)."""
    d_meas = null_5k - null_1k

    def nulls(c, X):
        n1, _ = null_angle(*pair_1k, X, c, cut_sra, guess=null_1k, **kw)
        n5, _ = null_angle(*pair_5k, X, c, cut_sra, guess=null_5k, **kw)
        return n1, n5

    c = float(null_1k if cut_vta is None else cut_vta)
    X = float(cut_sra - null_1k)                                   # start: SRA matched at the 1 kHz null
    n1 = n5 = np.nan
    ok = False
    for it in range(1, iters + 1):
        n1, n5 = nulls(c, X)
        res = (np.array([n1 - null_1k, n5 - null_5k]) if cut_vta is None
               else np.array([(n5 - n1) - d_meas]))
        if np.max(np.abs(res)) < tol:
            ok = True
            break
        h = 0.5
        if cut_vta is None:
            a1, a5 = nulls(c + h, X)
            b1, b5 = nulls(c, X + h)
            J = np.array([[(a1 - n1) / h, (b1 - n1) / h], [(a5 - n5) / h, (b5 - n5) / h]])
            try:
                dx = np.linalg.solve(J, -res)
            except np.linalg.LinAlgError:
                break
            c += float(np.clip(dx[0], -3, 3))
            X += float(np.clip(dx[1], -6, 6))
        else:
            b1, b5 = nulls(c, X + h)
            dsh = ((b5 - b1) - (n5 - n1)) / h
            if abs(dsh) < 1e-6:
                break
            X += float(np.clip(-res[0] / dsh, -6, 6))
    if cut_vta is not None:   # a fixed cut VTA must also reproduce the absolute null angles, not only their shift
        ok = ok and max(abs(n1 - null_1k), abs(n5 - null_5k)) < 0.3
    return dict(X=X, cut_vta=c, n1_model=n1, n5_model=n5, sra_1k=null_1k + X, sra_5k=null_5k + X,
                sra_err_1k=null_1k + X - cut_sra, sra_err_5k=null_5k + X - cut_sra, ok=ok, iterations=it)


# ----------------------------------------------------------------------------- report and figure
def _khz(f):
    return f"{f / 1000:.3g} kHz"


def report(null_lo, null_hi, cut_sra=92.0, cut_vta=None, L=38.0, r=2.5, rad_mm=None, v_cms=3.8,
           pair_lo=PAIR_1K, pair_hi=PAIR_5K, sums=None, fixed_X=None, fixed_c=None, grid_span=None):
    """Fit X and the cut VTA to the nulls of two tone pairs (lower and higher sum frequency), then the model
    curves for the figure. pair_lo / pair_hi are the measured (f1, f2) of the two parts."""
    kw = dict(L=L, r=r, rad_mm=rad_mm, v_cms=v_cms)
    s_lo, s_hi = sum(pair_lo), sum(pair_hi)
    if fixed_X is not None and fixed_c is not None:
        # what-if: no fit, draw the model for the given X and cut VTA (the nulls then move away from the measured ones)
        n1, _ = null_angle(*pair_lo, fixed_X, fixed_c, cut_sra, guess=null_lo, **kw)
        n5, _ = null_angle(*pair_hi, fixed_X, fixed_c, cut_sra, guess=null_hi, **kw)
        sol = dict(X=float(fixed_X), cut_vta=float(fixed_c), n1_model=n1, n5_model=n5, sra_1k=n1 + fixed_X,
                   sra_5k=n5 + fixed_X, sra_err_1k=n1 + fixed_X - cut_sra, sra_err_5k=n5 + fixed_X - cut_sra,
                   ok=True, iterations=0, whatif=True)
    else:
        sol = solve_sra(null_lo, null_hi, cut_sra=cut_sra, cut_vta=cut_vta, pair_1k=pair_lo, pair_5k=pair_hi, **kw)
    X, c = sol["X"], sol["cut_vta"]
    if sums is None:
        base = [500.0, 1000.0, 2000.0, 3000.0, 5000.0, 7000.0, 10000.0]
        sums = sorted(set([b for b in base if abs(b / s_lo - 1) > 0.08 and abs(b / s_hi - 1) > 0.08] + [s_lo, s_hi]))
    pairs = {s_lo: tuple(pair_lo), s_hi: tuple(pair_hi)}
    ratio = pair_lo[1] / pair_lo[0]
    nf = null_vs_frequency(X, c, cut_sra, sums, pairs=pairs, ratio=ratio, **kw)
    nf_matched = null_vs_frequency(None, c, cut_sra, sums, pairs=pairs, ratio=ratio, **kw)
    lo_g, hi_g = min(null_lo, null_hi) - 8.0, max(null_lo, null_hi) + 8.0
    if grid_span is not None:
        lo_g, hi_g = min(lo_g, grid_span[0]), max(hi_g, grid_span[1])
    grid = np.arange(lo_g, hi_g + 1e-9, 1.0)
    curves = {nm: np.array([im_percent(*pair, v, v + X, c, cut_sra, **kw) for v in grid])
              for nm, pair in (("lo", pair_lo), ("hi", pair_hi))}
    sol.update(dict(cut_sra=cut_sra, L=L, r=r, rad_mm=rad_mm, v_cms=v_cms, null_lo=null_lo, null_hi=null_hi,
                    null_1k=null_lo, null_5k=null_hi, pair_lo=tuple(pair_lo), pair_hi=tuple(pair_hi),
                    sum_lo=s_lo, sum_hi=s_hi, vta_match=cut_sra - X, freq=nf, freq_matched=nf_matched,
                    grid=grid, curves=curves))
    return sol


# ----------------------------------------------------------------------------- band-angle frame (the DIN record)
BAND_C0 = 40.0     # internal mirror constant: the model sweeps the PLAYBACK tilt, the record sweeps the CUT tilt


def report_band(null_lo, null_hi, cut_x=76.0, L=38.0, r=2.5, rad_mm=None, v_cms=3.8,
                pair_lo=PAIR_1K, pair_hi=PAIR_5K, fit=None, err=None):
    """Fit in the frame of the test record. The x-axis is the band angle = the CUT VTA of the band, the cartridge is
    fixed, and the cut SRA of a band is its band angle + cut_x (cut_x = cut SRA - cut VTA of the record, 91 - 15 = 76).
    Raising the band angle tilts the cut like LOWERING the playback VTA, so the model (which tilts the cartridge) is
    run mirrored: playback tilt v = BAND_C0 - band angle. Both errors then move together, SRA error = VTA error + const.

    null_lo / null_hi : measured null band angles at the lower / higher sum frequency.
    fit, err          : what-if. fit = a result of this function, err = SRA error at the null to draw (instead of the
                        fitted one); the cartridge VTA stays as fitted.
    Returns a dict with band-angle quantities: cart_sra, cart_vta, cart_X, sra_err_1k, cut_sra_1k, band_match,
    null_lo, null_hi, n1_model, n5_model, grid, curves, freq, freq_matched (angles in the band-angle frame)."""
    C0 = BAND_C0
    if fit is not None and err is not None:
        Xm = fit["X_model"] + (err - fit["sra_err_1k"])
        kwn = dict(L=L, r=r, rad_mm=rad_mm, v_cms=v_cms)
        for _ in range(3):      # the null moves with X: make the SRA error AT the new null equal to the requested one
            n1v = null_angle(*pair_lo, Xm, fit["c_model"], 92.0, guess=C0 - null_lo, **kwn)[0]
            Xm += err - (n1v + Xm - 92.0)
        rv = report(C0 - null_lo, C0 - null_hi, 92.0, None, L, r, rad_mm, v_cms, pair_lo=pair_lo, pair_hi=pair_hi,
                    fixed_X=Xm, fixed_c=fit["c_model"], grid_span=(C0 - 30.0, C0 - 6.0))
        wi = True
    else:
        rv = report(C0 - null_lo, C0 - null_hi, 92.0, None, L, r, rad_mm, v_cms, pair_lo=pair_lo, pair_hi=pair_hi, grid_span=(C0 - 30.0, C0 - 6.0))
        wi = False
    n1b, n5b = C0 - rv["n1_model"], C0 - rv["n5_model"]
    e_lo = rv["sra_err_1k"]
    ref_lo = n1b if wi else null_lo                      # band of the 1 kHz null that the numbers refer to
    cut_sra_1k = ref_lo + cut_x
    cart_sra = cut_sra_1k + e_lo
    cart_vta = C0 - rv["cut_vta"]
    order = np.argsort(C0 - rv["grid"])
    out = dict(rv)
    out.update(dict(
        band_frame=True, whatif=wi, cut_x=cut_x, X_model=rv["X"], c_model=rv["cut_vta"],
        null_lo=null_lo, null_hi=null_hi, n1_model=n1b, n5_model=n5b,
        sra_err_1k=e_lo, cut_sra_1k=cut_sra_1k, cart_sra=cart_sra, cart_vta=cart_vta, cart_X=cart_sra - cart_vta,
        band_match=C0 - rv["vta_match"], grid=(C0 - rv["grid"])[order],
        curves={k: np.asarray(v)[order] for k, v in rv["curves"].items()},
        freq=[(f, C0 - n, im) for f, n, im in rv["freq"]],
        freq_matched=[(f, C0 - n, im) for f, n, im in rv["freq_matched"]],
        ok=rv["ok"]))
    return out


def plot_report(rep, style="dark", measured=None, wav_name=None):
    """Two panels: IM vs VTA at the two frequencies (model), and null VTA vs sum frequency (model and measured)."""
    import matplotlib.pyplot as plt
    if style == "dark":
        bg, fg, grid_c, c1, c5, cm = "#1a1a2e", "#f5f5f0", "#555577", "#4a9eda", "#e07070", "#aaaaaa"
    else:
        bg, fg, grid_c, c1, c5, cm = "white", "#222222", "#cccccc", "#1f77b4", "#d62728", "#777777"
    fig = plt.figure(figsize=(12.5, 6.1))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.2, 1.0], hspace=0.38)
    top = fig.add_subplot(gs[0, :])
    a = fig.add_subplot(gs[1, 0])
    b = fig.add_subplot(gs[1, 1])
    fig.patch.set_facecolor(bg)
    top.set_facecolor(bg)
    top.axis("off")
    kl = _khz(rep["sum_lo"])
    wi = bool(rep.get("whatif"))
    n_lo_show = rep["n1_model"] if wi else rep["null_lo"]
    bf = bool(rep.get("band_frame"))
    if bf:
        n_lo_show = rep["n1_model"] if wi else rep["null_lo"]
        items = [
            ("Cartridge SRA", f"{rep['cart_sra']:.1f}\u00b0", f"cut X {rep['cut_x']:g}\u00b0 = cut SRA \u2212 cut VTA"),
            ("SRA error at the null", f"{rep['sra_err_1k']:+.1f}\u00b0",
             f"vs cut SRA {rep['cut_sra_1k']:.1f}\u00b0 at the {n_lo_show:.1f}\u00b0 band" + (" (what-if)" if wi else "")),
            (f"VTA at the {kl} null", f"{n_lo_show:.1f}\u00b0", "model" if wi else "measured"),
            ("VTA, low-frequency limit", f"{rep['cart_vta']:.1f}\u00b0",
             f"model: {rep['cart_vta'] - n_lo_show:+.1f}\u00b0 vs the {kl} null"),
            ("Cartridge X = SRA \u2212 VTA", f"{rep['cart_X']:.1f}\u00b0", "at the cartridge VTA"),
            ("Band where SRA error = 0", f"{rep['band_match']:.1f}\u00b0",
             f"cut SRA {rep['band_match'] + rep['cut_x']:.1f}\u00b0 there"),
        ]
    else:
      items = [
        ("X = SRA \u2212 VTA", f"{rep['X']:.1f}\u00b0", "what-if" if wi else "fitted"),
        (f"SRA at the {kl} null", f"{n_lo_show + rep['X']:.1f}\u00b0", ""),
        ("SRA error at the null", f"{n_lo_show + rep['X'] - rep['cut_sra']:+.1f}\u00b0",
         f"vs cut SRA {rep['cut_sra']:g}\u00b0" + (" (what-if)" if wi else " (fitted)")),
        (f"VTA at the {kl} null", f"{n_lo_show:.1f}\u00b0", "model" if wi else "measured"),
        ("VTA, low-frequency limit", f"{rep['cut_vta']:.1f}\u00b0", f"model: {rep['cut_vta'] - n_lo_show:+.1f}\u00b0 vs the {kl} null"),
        ("VTA where SRA = cut SRA", f"{rep['cut_sra'] - rep['X']:.1f}\u00b0", "SRA error 0, all nulls meet"),
      ]
    for i, (lab, val, sub) in enumerate(items):
        x0 = 0.005 + i / 6.0
        top.text(x0, 0.86, lab, transform=top.transAxes, color=fg, fontsize=8.5, va="center")
        top.text(x0, 0.45, val, transform=top.transAxes, color=fg, fontsize=20, va="center")
        top.text(x0, 0.04, sub, transform=top.transAxes, color=cm, fontsize=8, va="center")
    if wav_name:
        top.text(0.5, -0.62, f"WAV: {wav_name}", transform=top.transAxes, color=fg, fontsize=10.5,
                 ha="center", va="center",
                 bbox=dict(boxstyle="round,pad=0.35", facecolor=bg, edgecolor=grid_c))
    setup = (f"cut X {rep['cut_x']:g}\u00b0 assumed (cut SRA = band angle + cut X)" if bf
             else f"cut SRA {rep['cut_sra']:g}\u00b0 assumed")
    fig.text(0.5, 0.005, f"groove model: rigid stylus, contact line {rep['L']:g} \u00b5m, ridge {rep['r']:g} \u00b5m, "
             f"{setup}; nulls measured {rep['null_lo']:.2f}\u00b0 ({kl}) and "
             f"{rep['null_hi']:.2f}\u00b0 ({_khz(rep['sum_hi'])})", ha="center", va="bottom", color=cm, fontsize=8)
    for ax in (a, b):
        ax.set_facecolor(bg)
        ax.tick_params(colors=fg)
        for sp in ax.spines.values():
            sp.set_color(fg)
        ax.xaxis.label.set_color(fg)
        ax.yaxis.label.set_color(fg)
        ax.title.set_color(fg)
        ax.grid(color=grid_c, alpha=0.6)
    g = rep["grid"]
    lab_lo = f"{_khz(rep['sum_lo'])} sum ({rep['pair_lo'][0]:.0f} + {rep['pair_lo'][1]:.0f} Hz)"
    lab_hi = f"{_khz(rep['sum_hi'])} sum ({rep['pair_hi'][0]:.0f} + {rep['pair_hi'][1]:.0f} Hz)"
    a.plot(g, rep["curves"]["lo"], color=c1, lw=2, label=lab_lo.replace(" (", "\n("))
    a.plot(g, rep["curves"]["hi"], color=c5, lw=2, label=lab_hi.replace(" (", "\n("))
    if measured:
        for col, key, lab in ((c1, "lo", lab_lo), (c5, "hi", lab_hi)):
            if measured.get(key) is not None:
                ang_, im_ = measured[key]
                a.plot(ang_, im_, "o:", color=col, lw=1.6, ms=8, mec=fg, label="measured\n" + lab.split(" (")[0])
    for col, key, mkey in ((c1, "null_lo", "n1_model"), (c5, "null_hi", "n5_model")):
        xv = rep[mkey] if rep.get("whatif") else rep[key]       # what-if: the null of the model curve
        a.axvline(xv, color=col, ls="--", lw=1)
        a.text(xv, a.get_ylim()[0], f" {xv:.1f}\u00b0", color=col, va="bottom", fontsize=11)
    if bf:
        a.set_xlabel("band angle = cut VTA [\u00b0]  (cut SRA = band angle + %g\u00b0)" % rep["cut_x"])
    else:
        a.set_xlabel("playback VTA [\u00b0]  (SRA = VTA + %.1f\u00b0)" % rep["X"])
    a.set_ylabel("IM sum product [%]")
    if rep.get("whatif"):
        a.set_title(("IM vs band angle" if bf else "IM vs VTA") + ": what-if model (lines)" + (" and measured bands (dots)" if measured else ""))
    else:
        a.set_title(("IM vs band angle" if bf else "IM vs VTA") + ": model (lines) and measured bands (dots)" if measured else
                    "Model: IM vs VTA, nulls at the measured angles")
    leg = a.legend(facecolor=bg, edgecolor=grid_c, loc="upper center", fontsize=8, labelspacing=0.5, borderpad=0.5)
    for t in leg.get_texts():
        t.set_color(fg)
    if measured:
        a.autoscale()
    fs = [x[0] / 1000 for x in rep["freq"]]
    b.plot(fs, [x[1] for x in rep["freq"]], "o-", color="#f0c040", lw=2,
           label=("model\ncartridge SRA %.1f\u00b0\n(error %+.1f\u00b0 at the null)" % (rep["cart_sra"], rep["sra_err_1k"]))
           if bf else "model, SRA = VTA + X  (X = %.1f\u00b0)" % rep["X"])
    b.plot([x[0] / 1000 for x in rep["freq_matched"]], [x[1] for x in rep["freq_matched"]], "s--", color=cm, lw=1.5,
           label="model, SRA error\nzero (no shift)" if bf else "model, SRA matched (no shift)")
    b.plot([rep["sum_lo"] / 1000, rep["sum_hi"] / 1000], [rep["null_lo"], rep["null_hi"]], "D", color="#5cb85c", ms=11,
           mec=fg, label="measured nulls")
    if rep.get("whatif"):
        b.plot([rep["sum_lo"] / 1000, rep["sum_hi"] / 1000], [rep["n1_model"], rep["n5_model"]], "o", color="#f0c040",
               ms=9, mec=fg, label="model nulls (what-if)")
    ym = rep["band_match"] if bf else rep["vta_match"]
    b.axhline(ym, color=cm, ls=":", lw=1)
    b.text(fs[-1], ym, ("band where SRA error = 0 " if bf else "VTA where SRA = cut SRA "), ha="right", va="bottom",
           color=cm, fontsize=9)
    b.set_xscale("log")
    ticks = [0.5, 1, 2, 3, 5, 7, 10]
    b.set_xticks(ticks)
    b.set_xticklabels([f"{t:g}" for t in ticks])
    b.set_xlabel("sum frequency [kHz]")
    b.set_ylabel("null band angle [\u00b0]" if bf else "null VTA [\u00b0]")
    b.set_title("Null angle vs frequency")
    leg = b.legend(facecolor=bg, edgecolor=grid_c, loc="upper right", bbox_to_anchor=(1.0, 0.92), fontsize=8, labelspacing=0.5) if bf else b.legend(facecolor=bg, edgecolor=grid_c, loc="lower left")
    for t in leg.get_texts():
        t.set_color(fg)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.97, bottom=0.12, wspace=0.18)
    return fig


SIM_FREQS = (500.0, 750.0, 1000.0, 1500.0, 2000.0, 3000.0, 4000.0, 5000.0, 7000.0, 10000.0)
SIM_COLORS = ("#2e9e5b", "#1f77b4", "#e8a317", "#d62728", "#9467bd")


def plot_distortion(freqs, curves, style="dark", ylog=False, setup=""):
    """Two panels: 2nd harmonic vs tone frequency and DIN IM product (f1+f2 relative to f1) vs sum frequency.
    curves: list of dict(label, hd2, imd)."""
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mt
    if style == "dark":
        bg, fg, grid_c = "#1a1a2e", "#f5f5f0", "#555577"
    else:
        bg, fg, grid_c = "white", "#222222", "#cccccc"
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 5.2))
    fig.patch.set_facecolor(bg)
    ticks = [500, 1000, 2000, 3000, 5000, 7000, 10000]
    for ax, key, title, xl in ((axs[0], "hd2", "2nd harmonic distortion", "tone frequency [kHz]"),
                               (axs[1], "imd", "Intermodulation, DIN sum product f1+f2", "sum frequency f1+f2 [kHz]")):
        ax.set_facecolor(bg)
        for k, c in enumerate(curves):
            ax.plot(freqs, c[key], "o-", color=SIM_COLORS[k % len(SIM_COLORS)], lw=2, ms=4, label=c["label"])
        ax.set_xscale("log")
        if ylog:
            ax.set_yscale("log")
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v / 1000:g}"))
        ax.xaxis.set_minor_formatter(mt.NullFormatter())
        ax.set_xlabel(xl, color=fg)
        ax.set_ylabel("distortion [%]", color=fg)
        ax.set_title(title, color=fg)
        ax.grid(color=grid_c, alpha=0.6)
        ax.tick_params(colors=fg, which="both")
        for sp in ax.spines.values():
            sp.set_color(grid_c)
        if not ylog:
            ax.set_ylim(bottom=0)
        leg = ax.legend(facecolor=bg, edgecolor=grid_c, loc="upper left", fontsize=9)
        for t in leg.get_texts():
            t.set_color(fg)
    if setup:
        fig.text(0.5, 0.005, setup, ha="center", va="bottom", fontsize=8, color=grid_c if style == "dark" else "#777777")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig
