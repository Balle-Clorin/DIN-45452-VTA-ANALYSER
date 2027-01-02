"""
DIN 45 452 — VTA Analyser — Streamlit app
════════════════════════════════════════════════════════════════════════════
Upload a WAV recording of the DIN 45 452 test bands (Part II: 370 + 630 Hz,
1 kHz sum / Part I: 1850 + 3150 Hz, 5 kHz sum / or custom tones) and get the
interpolated VTA both via the official DIN formula and a parabolic fit.
"""

import io
import os
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import FancyBboxPatch

from din45452_sra import (report_band as sra_report_band, plot_report as sra_plot_report,
                          distortion_vs_frequency, plot_distortion, SIM_FREQS, SIM_MODES)
from din45452_core import (
    analyse, parabola_curve, find_parts,
    DEFAULT_BAND_ANGLES,
    DEFAULT_BAND_THRESH_DB, DEFAULT_MIN_BAND_DURATION, DEFAULT_SKIP_EDGES,
)

st.set_page_config(page_title="DIN 45 452 VTA Analyser", page_icon="🎧", layout="wide")

# Test-record presets: (nominal low tone Hz, nominal high tone Hz, short name).
# The nominal values only tell the analyser where to look; the actual tone
# frequencies (turntable speed error) are found automatically within +-5 %.
AUTO_LABEL = "Auto-detect the tone pairs in the file (recommended)"
RECORD_PRESETS = {
    AUTO_LABEL:                                             "AUTO",
    "DIN 45 452 Part II \u2014 1 kHz sum (370 + 630 Hz)":   (370.0, 630.0, "DIN 45 452 Part II"),
    "DIN 45 452 Part I \u2014 5 kHz sum (1850 + 3150 Hz)":  (1850.0, 3150.0, "DIN 45 452 Part I"),
    "Custom frequencies\u2026":                              None,
}


def _hz_label(f: float) -> str:
    """'1 kHz' / '5 kHz' / '370 Hz' style label for a frequency."""
    return f"{f / 1000:g} kHz" if f >= 1000 else f"{f:g} Hz"

# ─────────────────────────────────────────────────────────────────────────────
#  STYLE
# ─────────────────────────────────────────────────────────────────────────────
DARK  = '#1a1a2e'
LIGHT = '#f5f5f0'
BLUE  = '#4a9eda'
RED   = '#e07070'
GREEN = '#5cb85c'
GREY  = '#888888'
GOLD  = '#f0c040'
CYAN  = '#40d0d0'
WHITE = '#ffffff'
DIM   = '#aaaaaa'


def plot_results(res: dict, plot_title: str, description: str, wav_name: str,
                 f_low_nom: float, f_high_nom: float, record_name: str, phase_panel: bool = False):
    angles     = res['angles']
    rel_L      = res['rel_L']
    rel_R      = res['rel_R']
    rel_avg    = res['rel_avg']
    fit_coeffs = res['fit_coeffs']

    ang_fine = np.linspace(angles[0], angles[-1], 200)
    fit_fine = parabola_curve(ang_fine, fit_coeffs)

    if phase_panel:
        fig = plt.figure(figsize=(16.5, 7.2))
        _gs = fig.add_gridspec(1, 2, width_ratios=[3, 2], wspace=0.2)
        ax, ax_ph = fig.add_subplot(_gs[0]), fig.add_subplot(_gs[1])
    else:
        fig, ax = plt.subplots(figsize=(10, 6.6))
        ax_ph = None
    fig.patch.set_facecolor(DARK)
    ax.set_facecolor(DARK)
    ax.grid(True, color='#333355', linewidth=0.5, linestyle='--', alpha=0.6)
    ax.set_axisbelow(True)

    ax.plot(angles, rel_L, 'o-', color=BLUE, lw=1.5, ms=6, label='L channel', alpha=0.85)
    ax.plot(angles, rel_R, '^--', color=RED, lw=1.5, ms=6, label='R channel', alpha=0.85)
    ax.plot(angles, rel_avg, 's-', color=GREEN, lw=2.5, ms=8, label='Average', zorder=5)
    ax.plot(ang_fine, fit_fine, '--', color=GREY, lw=1.2, label='Parabolic fit', alpha=0.7)

    vta_din  = res['vta_din']
    y_marker = float(np.interp(vta_din, res['angles'], res['rel_use']))
    pct_range = float(np.max(res['rel_use']) - np.min(res['rel_use']))
    y_offset = pct_range * 0.15
    ax.axvline(vta_din, color=GOLD, lw=1.2, linestyle=':', alpha=0.8)
    ax.annotate(f'DIN VTA\n{vta_din:.1f}\u00b0',
                xy=(vta_din, y_marker),
                xytext=(vta_din + 1.2, y_marker + y_offset),
                color=GOLD, fontsize=10, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=GOLD, lw=1.2))

    ax.set_xlabel('Recording angle (\u00b0)', color=LIGHT, fontsize=12)
    ax.set_ylabel(f'{_hz_label(f_low_nom + f_high_nom)} IM  (%  re {_hz_label(f_low_nom)} tone)',
                  color=LIGHT, fontsize=12)
    ax.set_xlim(4, 32)
    x_ticks = np.arange(6, 31, 2)
    ax.set_xticks(x_ticks)
    ax.set_xticklabels([f'{a}\u00b0' for a in x_ticks], color=LIGHT, fontsize=10)
    ax.tick_params(axis='x', colors=LIGHT, labelsize=10, labelcolor=LIGHT, labelbottom=True)
    ax.tick_params(axis='y', colors=LIGHT, labelsize=10, labelcolor=LIGHT)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'{v:.3f}%'))
    for sp in ax.spines.values():
        sp.set_color('#444466')

    all_vals = np.concatenate([rel_L, rel_R, rel_avg])
    y_margin = (np.max(all_vals) - np.min(all_vals)) * 0.15
    y_top    = max(0.0, np.min(all_vals) - y_margin)
    y_bottom = np.max(all_vals) + y_margin
    ax.set_ylim(y_top, y_bottom)

    ax.legend(loc='upper right', framealpha=0.25, facecolor=DARK,
              edgecolor='#555577', labelcolor=LIGHT, fontsize=10)
    fig.suptitle(plot_title, color=LIGHT, fontsize=14, fontweight='bold', y=0.97)
    ax.set_title(f'Tones: {res["f_low"]:.1f} + {res["f_high"]:.1f} Hz  '
                 f'\u2192  IM at {res["f_sum"]:.0f} Hz  |  '
                 f'{record_name}  \u2014  bands {angles[0]}\u00b0 to {angles[-1]}\u00b0',
                 color=GREY, fontsize=9, pad=4)

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.34 if ax_ph is not None else 0.30)
    if ax_ph is not None:
        _draw_phase_panel(ax_ph, res, record_name)

    vta_din    = res['vta_din']
    vta_interp = res['vta_interp']
    delta_A    = res['din_delta_A']
    delta_B    = res['din_delta_B']
    level_A    = res['din_level_A']
    level_B    = res['din_level_B']
    sign_str   = res['din_sign_str']
    formula    = (f'{delta_A:.0f}\u00b0 {sign_str} 4\u00b0\u00d7'
                  f'({level_A:.4f} / ({level_A:.4f} + {level_B:.4f}))')

    has_ph = ax_ph is not None
    strip_h = 0.20 if has_ph else 0.13
    strip_bg = FancyBboxPatch(
        (0.04, 0.03), 0.92, strip_h,
        boxstyle='round,pad=0.01',
        linewidth=1.5, edgecolor='#444466',
        facecolor='#0d1b2a', alpha=0.95,
        transform=fig.transFigure, zorder=5, clip_on=False,
    )
    fig.add_artist(strip_bg)

    LX, VX = 0.38, 0.41
    Y1, Y2 = (0.195, 0.065) if has_ph else (0.155, 0.068)

    fig.text(LX, Y1, 'DIN 45 452 VTA :', ha='right', va='center',
              transform=fig.transFigure, fontsize=11, fontweight='bold',
              color=WHITE, fontfamily='monospace', zorder=6)
    fig.text(VX, Y1, f'{vta_din:.1f}\u00b0', ha='left', va='center',
              transform=fig.transFigure, fontsize=16, fontweight='bold',
              color=GOLD, fontfamily='monospace', zorder=6)

    if has_ph:
        fig.text(LX, (Y1 + Y2) / 2, 'Phase null VTA :', ha='right', va='center',
                  transform=fig.transFigure, fontsize=11, fontweight='bold',
                  color=WHITE, fontfamily='monospace', zorder=6)
        fig.text(VX, (Y1 + Y2) / 2, f"{res['phase']['null']:.1f}\u00b0", ha='left', va='center',
                  transform=fig.transFigure, fontsize=16, fontweight='bold',
                  color='#e040fb', fontfamily='monospace', zorder=6)

    fig.text(LX, Y2, 'Parabolic VTA  :', ha='right', va='center',
              transform=fig.transFigure, fontsize=11, fontweight='bold',
              color=WHITE, fontfamily='monospace', zorder=6)
    fig.text(VX, Y2, f'{vta_interp:.1f}\u00b0', ha='left', va='center',
              transform=fig.transFigure, fontsize=16, fontweight='bold',
              color=CYAN, fontfamily='monospace', zorder=6)

    fig.text(0.56, (Y1 + Y2) / 2, '\u2502', ha='center', va='center',
              transform=fig.transFigure, fontsize=28, color='#444466', zorder=6)

    RX = 0.60
    fig.text(RX, Y1, f'\u03b4_A = {delta_A:.0f}\u00b0   IM = {level_A:.4f}%',
              ha='left', va='center', transform=fig.transFigure,
              fontsize=10, color=DIM, fontfamily='monospace', zorder=6)
    fig.text(RX, Y2, f'\u03b4_B = {delta_B:.0f}\u00b0   IM = {level_B:.4f}%',
              ha='left', va='center', transform=fig.transFigure,
              fontsize=10, color=DIM, fontfamily='monospace', zorder=6)
    fig.text(RX, (Y1 + Y2) / 2, f'= {formula}', ha='left', va='center',
              transform=fig.transFigure, fontsize=9, color=DIM,
              fontfamily='monospace', zorder=6)

    info_text = f'{description}     WAV: {wav_name}'
    fig.text(0.5, 0.015, info_text, ha='center', va='bottom',
              transform=fig.transFigure, color=LIGHT, fontsize=8,
              bbox=dict(boxstyle='round,pad=0.3', facecolor='#111122',
                        edgecolor='#444466', alpha=0.8), zorder=6)

    return fig


def _draw_phase_panel(ax, res: dict, record_name: str):
    """Right-hand panel: the signed VTA part of the f1+f2 product against band angle; zero at the phase null."""
    ph = res['phase']
    angles = np.asarray(res['angles'], dtype=float)
    vp = np.asarray(ph['vta_part'], dtype=float)
    YEL, MAG = '#e8a317', '#e040fb'
    ax.set_facecolor(DARK)
    ax.grid(True, color='#333355', linewidth=0.5, linestyle='--', alpha=0.6)
    ax.set_axisbelow(True)
    ax.axhline(0, color=GREY, lw=1.0)
    ax.plot(angles, vp, 'o-', color=YEL, lw=2.5, ms=8, label='f1+f2 sum product, VTA part', zorder=5)
    ax.axvline(ph['null'], color=MAG, lw=1.4, ls='-.', zorder=4)
    ax.plot([ph['null']], [0.0], 'o', color=MAG, ms=10, zorder=6)
    span = float(np.max(vp) - np.min(vp)) or 1.0
    ax.annotate(f"phase null\n{ph['null']:.1f}\u00b0", xy=(ph['null'], 0.0),
                xytext=(ph['null'] + 1.5, -0.32 * span if vp[0] < vp[-1] else 0.32 * span),
                color=MAG, fontsize=10, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=MAG, lw=1.2))
    ax.set_xlabel('Recording angle (\u00b0)', color=LIGHT, fontsize=12)
    ax.set_ylabel(f"{_hz_label(res['f_sum'])} IM, VTA part  (%  re {_hz_label(res['f_low'])} tone, signed)",
                  color=LIGHT, fontsize=12)
    ax.set_xlim(4, 32)
    x_ticks = np.arange(6, 31, 4)
    ax.set_xticks(x_ticks)
    ax.set_xticklabels([f'{a}\u00b0' for a in x_ticks], color=LIGHT, fontsize=10)
    ax.tick_params(axis='y', colors=LIGHT, labelsize=10, labelcolor=LIGHT)
    for sp in ax.spines.values():
        sp.set_color('#444466')
    ax.legend(loc='upper left', framealpha=0.25, facecolor=DARK, edgecolor='#555577', labelcolor=LIGHT, fontsize=9)
    ax.set_title('Phase null curve: crosses zero at the phase null', color=LIGHT, fontsize=12, fontweight='bold', pad=8)


# ─────────────────────────────────────────────────────────────────────────────
#  ANALYSIS (cached)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False, max_entries=4)
def run_analysis(_uploaded, file_key, band_angles, f_low_nom, f_high_nom,
                 band_thresh_db, min_band_duration, skip_edges, channel, band_times=None, riaa=False):
    """Run the analysis once per (file, settings) and keep only the small
    result dict. `_uploaded` is excluded from hashing (leading underscore);
    `file_key` identifies the file instead. The upload is read in place, so
    no second copy of the WAV is made in memory."""
    log_lines = []
    _uploaded.seek(0)
    res = analyse(
        _uploaded,
        band_angles=list(band_angles),
        f_low_nom=f_low_nom,
        f_high_nom=f_high_nom,
        band_thresh_db=band_thresh_db,
        min_band_duration=min_band_duration,
        skip_edges=skip_edges,
        channel=channel,
        log=log_lines.append,
        band_times=band_times,
        riaa=riaa,
    )
    _release_memory()
    return res, log_lines


@st.cache_data(show_spinner=False, max_entries=4)
def run_parts(_uploaded, file_key, band_thresh_db, min_band_duration, skip_edges):
    """Find the groups of two-tone bands in the file (any tone pair, any pause between them)."""
    log_lines = []
    _uploaded.seek(0)
    parts = find_parts(_uploaded, band_thresh_db=band_thresh_db, min_band_duration=min_band_duration,
                       skip_edges=skip_edges, log=log_lines.append)
    return parts, log_lines


def _release_memory():
    """Hand freed analysis buffers back to the OS (glibc keeps them otherwise,
    so a second analysis in the same session would start from a higher level)."""
    import gc
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass            # not glibc / not Linux: nothing to do



# ─────────────────────────────────────────────────────────────────────────────
#  STYLUS RAKE ANGLE (SRA) FROM THE NULL SHIFT 1 kHz -> 5 kHz
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False, max_entries=8)
def run_band(n_lo, n_hi, cut_x, L, r, rad, v, pair_lo, pair_hi, fit=None, err=None):
    """Groove-model fit in the frame of the DIN record (band angle = cut VTA, cut SRA = band angle + cut X)."""
    return sra_report_band(n_lo, n_hi, cut_x, L, r, rad, v, pair_lo=pair_lo, pair_hi=pair_hi, fit=fit, err=err)


def sra_section():
    st.divider()
    st.header("Stylus rake angle (SRA) from the null shift")
    st.caption(
        "The null of a higher-frequency band group normally lies a few degrees away from the null of a lower one "
        "(for example 5 kHz against 1 kHz). In the groove model (rigid line-contact stylus, as in the SRA/VTA emulator) "
        "this is an SRA error: the bands are cut at different angles, and if the cut SRA rises with the band angle "
        "(cut SRA = cut VTA + cut X) the cartridge sees a VTA error and an SRA error that change together. The VTA "
        "term of the IM is the same at all frequencies, the SRA term grows with frequency, so the minimum is pulled "
        "away from the cartridge VTA, more at the higher frequency. From the two measured nulls the model gives the "
        "SRA error and, with the cut X of the record, the cartridge SRA. The nulls and tones of the analysed band "
        "groups are filled in (the lowest and the highest sum frequency found), or type them."
    )
    nl = st.session_state.get("nulls", {})
    sig = tuple(sorted((k, round(v["null"], 2)) for k, v in nl.items()))
    if sig and st.session_state.get("sra_sig") != sig:
        items = sorted(nl.values(), key=lambda v: v["sum"])
        lo_, hi_ = items[0], items[-1]
        if len(items) == 1:
            if lo_["sum"] < 3000:
                hi_ = None
            else:
                lo_, hi_ = None, lo_
        for pre, it in (("a", lo_), ("b", hi_)):
            if it is not None:
                st.session_state[f"sra_f1{pre}"] = float(round(it["f_low"], 1))
                st.session_state[f"sra_f2{pre}"] = float(round(it["f_high"], 1))
                st.session_state[f"sra_n{pre}"] = float(round(it["null"], 2))
        st.session_state["sra_sig"] = sig
    for k_, v_ in (("sra_f1a", 370.0), ("sra_f2a", 630.0), ("sra_na", 20.0),
                   ("sra_f1b", 1850.0), ("sra_f2b", 3150.0), ("sra_nb", 16.0)):
        st.session_state.setdefault(k_, v_)
    ca = st.columns(3)
    f1a = ca[0].number_input("Lower sum: low tone (Hz)", 100.0, 8000.0, step=1.0, format="%.1f", key="sra_f1a")
    f2a = ca[1].number_input("Lower sum: high tone (Hz)", 100.0, 12000.0, step=1.0, format="%.1f", key="sra_f2a")
    na = ca[2].number_input("Lower sum: null VTA (\u00b0)", 3.0, 40.0, step=0.05, format="%.2f", key="sra_na",
                             help="The DIN-interpolated VTA of the bands with the lower sum frequency.")
    cb = st.columns(3)
    f1b = cb[0].number_input("Higher sum: low tone (Hz)", 100.0, 8000.0, step=1.0, format="%.1f", key="sra_f1b")
    f2b = cb[1].number_input("Higher sum: high tone (Hz)", 100.0, 12000.0, step=1.0, format="%.1f", key="sra_f2b")
    nb = cb[2].number_input("Higher sum: null VTA (\u00b0)", 3.0, 40.0, step=0.05, format="%.2f", key="sra_nb",
                             help="The DIN-interpolated VTA of the bands with the higher sum frequency.")
    s_lo, s_hi = f1a + f2a, f1b + f2b
    st.caption(f"Sum frequencies: {s_lo / 1000:.3g} kHz and {s_hi / 1000:.3g} kHz.")
    d1, d2, d3, d4 = st.columns(4)
    cut_x = d1.number_input("Cut X of the record = cut SRA \u2212 cut VTA (\u00b0)", 50.0, 100.0, 76.0, 0.5,
                             key="sra_cutx",
                             help="Assumed: the DIN record is cut at 15\u00b0 VTA and 91\u00b0 SRA, so X = 91 \u2212 15 = 76\u00b0, "
                                  "and this relation holds for the other band angles. The SRA error does not depend on "
                                  "this number; the absolute cartridge SRA follows it degree for degree.")
    d2.caption("The cartridge VTA (on the scale of the band angles) is fitted together with the SRA error from the "
               "two nulls. It is a result, not an input (see the metrics below).")
    L = d3.number_input("Contact line length L (\u00b5m)", 4.0, 60.0, 38.0, 1.0, key="sra_L",
                         help="MicroRidge/MicroLine about 38 \u00b5m, Shibata about 25. The SRA calculation needs a "
                              "line-contact stylus: with an elliptical or conical tip the null shift is too small and the "
                              "result is unreliable.")
    r_t = d4.number_input("Ridge radius r (\u00b5m)", 1.5, 6.0, 2.5, 0.1, key="sra_r")
    rad, vel = None, 3.8
    st.caption("Groove radius of each test band (142 to 129 mm on the 5 kHz track, 116 to 103 mm on the 1 kHz track) and "
               "peak velocity 3.8 cm/s are built in for the DIN 45 452 record.")
    if s_hi < 1.5 * s_lo:
        st.warning("The two sum frequencies are close together: the null shift between them is then small and the "
                   "result is poorly determined. Use two parts that are well apart (for example 1 and 5 kHz).")
    pl, ph = (float(f1a), float(f2a)), (float(f1b), float(f2b))
    if st.button("Calculate SRA", key="sra_go", type="primary"):
        with st.spinner("Fitting the groove model (about 20 s)..."):
            rep = run_band(float(na), float(nb), float(cut_x), float(L), float(r_t), rad, float(vel), pl, ph)
        st.session_state["sra_rep"] = rep
        st.session_state["wi_err"] = float(round(rep["sra_err_1k"], 2))
        st.session_state["wi_sra"] = float(round(rep["cart_sra"], 2))
    rep = st.session_state.get("sra_rep")
    if rep is None:
        st.info("Press **Calculate SRA**.")
        return
    if abs(rep["null_lo"] - na) > 1e-6 or abs(rep["null_hi"] - nb) > 1e-6 or abs(rep["cut_x"] - cut_x) > 1e-6:
        st.warning("The angles or the cut X have changed since this result. Press Calculate again.")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    kl = f"{rep['sum_lo'] / 1000:.3g} kHz"
    m1.metric("Cartridge SRA", f"{rep['cart_sra']:.1f}\u00b0", f"cut X {rep['cut_x']:g}\u00b0", delta_color="off")
    m2.metric("SRA error at the null", f"{rep['sra_err_1k']:+.1f}\u00b0",
              f"vs cut SRA {rep['cut_sra_1k']:.1f}\u00b0 at the {na:.1f}\u00b0 band", delta_color="off")
    m3.metric(f"VTA at the {kl} null", f"{na:.1f}\u00b0", "measured", delta_color="off")
    m4.metric("VTA, low-frequency limit", f"{rep['cart_vta']:.1f}\u00b0",
              f"model: {rep['cart_vta'] - na:+.1f}\u00b0 vs the {kl} null", delta_color="off",
              help="The cartridge VTA on the band-angle scale, where the VTA error is zero. The SRA error pulls the "
                   "measured nulls away from it, more at higher frequency. The model extrapolates the nulls back to "
                   "low frequency, where the pull vanishes. It is a model estimate, not a measurement.")
    m5.metric("Cartridge X = SRA \u2212 VTA", f"{rep['cart_X']:.1f}\u00b0", "at the cartridge VTA", delta_color="off")
    m6.metric("Band where SRA error = 0", f"{rep['band_match']:.1f}\u00b0",
              f"cut SRA {rep['band_match'] + rep['cut_x']:.1f}\u00b0 there", delta_color="off")
    dev = max(abs(rep["n1_model"] - na), abs(rep["n5_model"] - nb))
    st.caption(f"Fitted model nulls {rep['n1_model']:.2f}\u00b0 and {rep['n5_model']:.2f}\u00b0 against measured "
               f"{na:.2f}\u00b0 and {nb:.2f}\u00b0 (largest difference {dev:.2f}\u00b0).")
    if not rep["ok"]:
        st.warning("The fit did not converge to 0.03\u00b0. The nulls may be outside what the model can produce "
                   "(very large shifts, or nulls with no shift, can fail), or one of them is not a clean minimum.")

    # ---- what-if: change the SRA error (or the cartridge SRA) of the model lines
    base_err, base_cut = float(rep["sra_err_1k"]), float(rep["cut_sra_1k"])

    def _from_err():
        st.session_state["wi_sra"] = float(round(base_cut + st.session_state["wi_err"], 2))

    def _from_sra():
        st.session_state["wi_err"] = float(round(st.session_state["wi_sra"] - base_cut, 2))

    def _reset():
        st.session_state["wi_err"] = float(round(base_err, 2))
        st.session_state["wi_sra"] = float(round(rep["cart_sra"], 2))

    st.session_state.setdefault("wi_err", float(round(base_err, 2)))
    st.session_state.setdefault("wi_sra", float(round(rep["cart_sra"], 2)))
    st.subheader("What-if: change the model lines")
    w1, w2, w3 = st.columns([2, 2, 1])
    w1.number_input("SRA error at the null (\u00b0), model lines", -30.0, 30.0, step=0.5, format="%.2f",
                    key="wi_err", on_change=_from_err,
                    help="Cartridge SRA minus cut SRA at the 1 kHz null band. Linked to the cartridge SRA. The fitted "
                         "value is the one that reproduces your measured nulls.")
    w2.number_input("Cartridge SRA (\u00b0), model lines", 60.0, 130.0, step=0.5, format="%.2f",
                    key="wi_sra", on_change=_from_sra)
    w3.write("")
    w3.write("")
    w3.button("Reset to fitted", on_click=_reset, key="wi_reset")
    err_w = float(st.session_state["wi_err"])
    if abs(err_w - base_err) > 0.02:
        with st.spinner("Drawing the model for the new SRA error (a few seconds)..."):
            fitkey = dict(X_model=float(rep["X_model"]), c_model=float(rep["c_model"]), sra_err_1k=base_err)
            rep_w = run_band(float(na), float(nb), float(cut_x), float(L), float(r_t), rad, float(vel), pl, ph,
                             fit=fitkey, err=err_w)
        st.caption(f"What-if: the model nulls are now {rep_w['n1_model']:.2f}\u00b0 and {rep_w['n5_model']:.2f}\u00b0 "
                   f"(shift {rep_w['n5_model'] - rep_w['n1_model']:+.2f}\u00b0), your measured nulls are {na:.2f}\u00b0 "
                   f"and {nb:.2f}\u00b0 (shift {nb - na:+.2f}\u00b0). The cartridge VTA stays at the fitted "
                   f"{rep['cart_vta']:.1f}\u00b0.")
    else:
        rep_w = rep
    wav_label = None
    _names = sorted({v_.get('name') for v_ in st.session_state.get('nulls', {}).values() if v_.get('name')})
    if _names:
        wav_label = " + ".join(_names)
    meas = {}
    for key, nv in (("lo", na), ("hi", nb)):
        for v_ in st.session_state.get("nulls", {}).values():
            if abs(v_["null"] - nv) < 0.02 and "angles" in v_:
                meas[key] = (v_["angles"], v_["im"])
    fig_s = sra_plot_report(rep_w, measured=meas or None, wav_name=wav_label)
    st.pyplot(fig_s, width='stretch')
    sb = io.BytesIO()
    fig_s.savefig(sb, format="png", dpi=150, bbox_inches="tight", facecolor=fig_s.get_facecolor())
    plt.close(fig_s)
    st.download_button("Download SRA plot as PNG", data=sb.getvalue(), file_name="din45452_sra_null_vs_frequency.png",
                       mime="image/png", key="sra_png")
    st.caption(
        "The result depends on the model: a rigid stylus (no vinyl compliance), the contact length and ridge radius entered, "
        "and the groove radius and level (3.8 cm/s) of the DIN bands, which are built in. The shift between the two nulls fixes the SRA error, which does not "
        "depend on the assumed cut X. The cartridge SRA follows the cut X degree for degree, and assumes that the cut SRA "
        "rises with the band angle (cut SRA = cut VTA + cut X) for all bands."
    )


# ─────────────────────────────────────────────────────────────────────────────
#  UI
# ─────────────────────────────────────────────────────────────────────────────

st.title("🎧 DIN 45 452 — VTA Analyser")
st.caption(
    "Measures Vertical Tracking Angle from a DIN 45 452 test-record recording "
    "(Part II: 370 + 630 Hz tones, 1 kHz sum product; Part I: 1850 + 3150 Hz "
    "tones, 5 kHz sum product; or custom tones). VTA is interpolated both via "
    "the official DIN formula (linear %) and a parabolic fit for comparison."
)

EXPL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "explanation")


@st.cache_data(show_spinner=False, max_entries=64)
def run_distortion(vta_err, sra_err, freqs, rad_mm, v_cms, L, r, mode="vertical"):
    return distortion_vs_frequency(vta_err, sra_err, list(freqs), rad_mm=rad_mm, v_cms=v_cms, L=L, r=r, mode=mode)


STYLUS_PRESETS = {
    "Line contact": (38.0, 2.5),
    "MicroRidge": (38.0, 2.5),
    "MicroLine": (38.0, 2.5),
    "Fine Line": (38.0, 2.5),
    "Shibata type": (25.0, 4.0),
    "Elliptical 0.2 x 0.7": (5.0, 5.1),
    "Elliptical 0.3 x 0.7": (5.0, 7.6),
    "Conical 0.5 mil": (1.0, 12.7),
    "Conical 0.7 mil": (1.0, 17.8),
    "Custom": None,
}


def _sim_preset(k):
    v = STYLUS_PRESETS.get(st.session_state.get(f"sim_st{k}"))
    if v:
        st.session_state[f"sim_L{k}"], st.session_state[f"sim_r{k}"] = float(v[0]), float(v[1])


def _sim_custom(k):
    st.session_state[f"sim_st{k}"] = "Custom"


def show_simulation():
    """Optional simulation: 2nd harmonic and DIN IM distortion against frequency for chosen VTA / SRA errors."""
    st.header("Simulation: distortion against frequency")
    st.markdown(
        "Distortion of a vertically modulated groove (the DIN 45 452 type of signal) as a function of frequency, for "
        "a combination of **VTA error** and **SRA error** (playback minus cut angle, in degrees) that you choose. "
        "Same groove model as the SRA analysis: rigid line-contact stylus, 45/45 groove. Left: second harmonic of one "
        "tone. Right: the DIN intermodulation product f1+f2 relative to f1 (f2/f1 = 630/370) against the sum frequency."
    )
    mode = st.selectbox("Signal", list(SIM_MODES), format_func=lambda k: SIM_MODES[k], key="sim_mode",
                        help="Vertical: the DIN 45 452 test bands. One channel only: a stereo-like signal. Mono lateral: L = R.")
    defaults = [(True, 0.0, 0.0), (True, 2.0, 2.0), (True, 6.0, 3.0), (True, 6.0, 0.0), (True, 0.0, 6.0)]
    combos = []
    cols = st.columns(5)
    for k, (c, (on0, v0, s0)) in enumerate(zip(cols, defaults)):
        with c:
            on = st.checkbox(f"Curve {k + 1}", value=on0, key=f"sim_on{k}")
            st.selectbox("Stylus", list(STYLUS_PRESETS), key=f"sim_st{k}", on_change=_sim_preset, args=(k,),
                         help="Choosing a type fills in typical L and r for it; you can edit them (then it says Custom).")
            ve = st.number_input("VTA error (\u00b0)", -15.0, 15.0, v0, 0.5, key=f"sim_v{k}")
            se = st.number_input("SRA error (\u00b0)", -15.0, 15.0, s0, 0.5, key=f"sim_s{k}")
            cl, cr = st.columns(2)
            Lk = cl.number_input("L (\u00b5m)", 0.5, 100.0, 38.0, 0.5, key=f"sim_L{k}", on_change=_sim_custom, args=(k,),
                                 help="Effective contact length along the groove wall (vertical direction).")
            rk = cr.number_input("r (\u00b5m)", 1.5, 25.0, 2.5, 0.1, key=f"sim_r{k}", on_change=_sim_custom, args=(k,),
                                 help="Tracing radius across the contact.")
            if on:
                combos.append((float(ve), float(se), float(Lk), float(rk), st.session_state.get(f"sim_st{k}", "Custom")))
    o1, o2 = st.columns(2)
    ylog = o1.checkbox("Logarithmic distortion axis", value=False, key="sim_ylog")
    with o2.expander("Groove settings and typical stylus values"):
        g1, g2 = st.columns(2)
        rad = g1.number_input("Groove radius (mm)", 50.0, 150.0, 120.0, 5.0, key="sim_rad")
        vel = g2.number_input("Peak velocity per tone (cm/s)", 0.5, 15.0, 3.8, 0.1, key="sim_vel")
        st.markdown(
            "**Typical values** (effective, approximate; the manufacturer's data give the tip radii, not L)\n\n"
            "| Stylus | L (\u00b5m) | r (\u00b5m) |\n|---|---|---|\n"
            "| MicroLine / MicroRidge / Fine Line | 30\u201340 | 2\u20133 |\n"
            "| Shibata type | 20\u201330 | 3\u20135 |\n"
            "| Elliptical, 0.2 x 0.7 mil | about 5 | 5 |\n"
            "| Elliptical, 0.3 x 0.7 mil | about 5 | 7.6 |\n"
            "| Conical 0.5 mil | about 1 | 12.7 |\n"
            "| Conical 0.7 mil | about 1 | 17.8 |\n\n"
            "r is the small radius of an elliptical tip (0.3 mil = 7.6 \u00b5m) or the tip radius of a conical one "
            "(0.7 mil = 17.8 \u00b5m). A rounded tip has almost no contact line, so an SRA error does little, but the "
            "tracing distortion is larger.")
    if not combos:
        st.info("Tick at least one curve.")
        return
    curves = []
    mixed = len({(c[2], c[3]) for c in combos}) > 1
    with st.spinner("Simulating..."):
        for ve, se, Lk, rk, stype in combos:
            h, i = run_distortion(ve, se, tuple(SIM_FREQS), float(rad), float(vel), Lk, rk, mode)
            lab = f"VTA error {ve:g}\u00b0, SRA error {se:g}\u00b0"
            if mixed:
                lab += f", {stype.lower()}" if stype != "Custom" else f", L {Lk:g} r {rk:g}"
            curves.append(dict(label=lab, hd2=h, imd=i))
    sty = (f"contact line {combos[0][2]:g} \u00b5m, ridge {combos[0][3]:g} \u00b5m" if not mixed
           else "stylus per curve, see legend (L and r set for each curve)")
    setup = (f"groove model: rigid stylus, {sty}, groove radius {rad:g} mm, "
             f"{vel:g} cm/s peak per tone, signal: {SIM_MODES[mode].split(' (')[0].lower()}, right channel; cut VTA 15\u00b0, cut SRA 91\u00b0 assumed")
    fig = plot_distortion(list(SIM_FREQS), curves, ylog=bool(ylog), setup=setup)
    st.pyplot(fig, width='stretch')
    sb = io.BytesIO()
    fig.savefig(sb, format="png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    st.download_button("Download plot as PNG", data=sb.getvalue(), file_name="din45452_distortion_simulation.png",
                       mime="image/png", key="sim_png")
    st.caption(
        "How to read it: a VTA error gives a distortion that is nearly the same at all frequencies, an SRA error gives "
        "a distortion that grows with frequency, and the tracing distortion of the stylus (error zero) grows with "
        "frequency too. The signs of the errors give the same distortion in this symmetric model, so only their size "
        "matters. The VTA error acts through the vertical motion of the stylus: full for vertical modulation, about half for "
        "one channel only, none for mono lateral. SRA error and tracing distortion do not depend on the signal type, so "
        "at high frequencies the three signals give almost the same result. This is a simulation of an ideal rigid stylus; the measured distortion is higher "
        "(vinyl compliance, record distortion, stylus wear, noise)."
    )


def show_explanation():
    """Render explanation/din45452_null_vs_frequency_SRA.md with its figures in the main area."""
    import re
    path = os.path.join(EXPL_DIR, "din45452_null_vs_frequency_SRA.md")
    if not os.path.exists(path):
        st.error("The explanation files are missing (folder 'explanation' next to streamlit_app.py).")
        return
    text = open(path, encoding="utf-8").read()
    pat = re.compile(r"^!\[(.*?)\]\((.+?)\)\s*$", re.M)
    pos = 0
    for m in pat.finditer(text):
        chunk = text[pos:m.start()].strip()
        if chunk:
            st.markdown(chunk)
        img = os.path.join(EXPL_DIR, m.group(2))
        if os.path.exists(img):
            st.image(img, caption=m.group(1), width='stretch')
        pos = m.end()
    tail = text[pos:].strip()
    if tail:
        st.markdown(tail)


view = st.sidebar.radio("View", ["Analyser", "Simulation", "Explanation"], horizontal=True, key="main_view")
if view == "Explanation":
    show_explanation()
    st.stop()
if view == "Simulation":
    show_simulation()
    st.stop()

REC_FLAT = "Flat (bypass phono stage) \u2013 recommended"
REC_RIAA = "RIAA-equalised (apply inverse RIAA)"
rec_type = st.sidebar.radio("Recording type", [REC_FLAT, REC_RIAA], key="rec_type",
                            help="Flat: raw cartridge signal, used as is. RIAA: the file was recorded through a normal "
                                 "RIAA phono preamp; the inverse RIAA curve is applied to the file before analysis.")
riaa = (rec_type == REC_RIAA)
if riaa:
    st.info(
        "**RIAA-equalised recording: the inverse RIAA curve is applied** to the file before the analysis, to recover "
        "the flat cartridge signal. This works only if the preamp's RIAA curve is accurate and the recording was not "
        "otherwise equalised (no IEC/rumble filter, no tone controls). A flat recording is still the more reliable "
        "choice, because any preamp deviation from the exact RIAA curve goes straight into the IM percentages.",
        icon="\u2139\ufe0f",
    )
else:
    st.warning(
        "**Flat recording expected (not RIAA).** Record the test record through a flat (bypass) phono stage, or a "
        "phono preamp with RIAA switched off. If your recording was made through a normal RIAA preamp, choose "
        "*RIAA-equalised* in the sidebar and the inverse RIAA curve is applied for you.",
        icon="\u26a0\ufe0f",
    )

with st.sidebar:
    st.header("Upload")
    uploaded = st.file_uploader("DIN 45 452 WAV recording (flat or RIAA, set above)", type=["wav"],
                                help="Flat / bypass recording preferred. For an RIAA-equalised recording choose RIAA above.")

    st.header("Test record")
    record_choice = st.selectbox("Record / tone pair", options=list(RECORD_PRESETS.keys()), index=0)
    preset = RECORD_PRESETS[record_choice]
    auto = (preset == "AUTO")
    if auto:
        f_low_nom = f_high_nom = None
        record_name = "Auto"
        st.caption("Every group of two-tone bands in the file is found by its own tones (Part II 1 kHz, Part I 5 kHz, "
                   "or any other pair), however long the pause between the groups, and analysed separately.")
    elif preset is None:
        c_lo, c_hi = st.columns(2)
        f_low_nom  = c_lo.number_input("F1 low tone (Hz)",  min_value=20.0, value=370.0, step=1.0)
        f_high_nom = c_hi.number_input("F2 high tone (Hz)", min_value=20.0, value=630.0, step=1.0)
        record_name = "Custom tones"
        st.caption(f"Sum (IM) product measured at F1 + F2 \u2248 {f_low_nom + f_high_nom:g} Hz.")
    else:
        f_low_nom, f_high_nom, record_name = preset
        st.caption(f"Sum (IM) product measured at F1 + F2 \u2248 {f_low_nom + f_high_nom:g} Hz. "
                   "Actual tone frequencies are detected automatically (\u00b15 %).")

    st.header("Setup notes")
    description = st.text_input("Cartridge / setup description", value="")

    channel = st.radio("Channel to report", options=["both", "L", "R"], index=0,
                        format_func=lambda c: {"both": "Both (average)", "L": "Left", "R": "Right"}[c])

    with st.expander("Advanced settings (defaults match DIN 45 452)"):
        band_angles_str = st.text_input(
            "Band angles (\u00b0, comma-separated)",
            value=", ".join(str(a) for a in DEFAULT_BAND_ANGLES),
        )
        band_thresh_db = st.number_input("Band detection threshold (dBFS)",
                                          value=float(DEFAULT_BAND_THRESH_DB), step=1.0)
        min_band_duration = st.number_input("Minimum band duration (s)",
                                             value=float(DEFAULT_MIN_BAND_DURATION), step=0.5)
        skip_edges = st.number_input("Skip edges of each band (s)",
                                      value=float(DEFAULT_SKIP_EDGES), step=0.1)

    st.divider()
    st.caption(
        "Record all 7 bands of the chosen part (6\u00b0, 10\u00b0, 14\u00b0, 18\u00b0, 22\u00b0, 26\u00b0, 30\u00b0) "
        "as one continuous WAV, FLAT / bypass phono preamp (or RIAA-equalised, with the RIAA option selected), both channels."
    )

if uploaded is None:
    st.info("Upload a WAV file in the sidebar to begin.")
    sra_section()
    st.stop()

try:
    band_angles = [int(a.strip()) for a in band_angles_str.split(",") if a.strip()]
except ValueError:
    st.error("Band angles must be a comma-separated list of integers, e.g. 6, 10, 14, 18, 22, 26, 30")
    st.stop()

if (not auto) and f_high_nom <= f_low_nom:
    st.error("F2 (high tone) must be higher than F1 (low tone).")
    st.stop()

file_key = f"{uploaded.name}|{uploaded.size}|{getattr(uploaded, 'file_id', '')}"


def render_result(res, log_lines, f_low_nom, f_high_nom, record_name, tag):
    """Headline numbers, warnings, plot, tables, log and PNG download of one analysed band group."""
    # which null goes to the SRA section: the DIN value, the parabolic value or one set by hand
    kmode, kval = f"nullmode_{tag}", f"nullval_{tag}"
    st.session_state.setdefault(kmode, "DIN 45 452")
    st.session_state.setdefault(kval, float(round(res['vta_din'], 2)))
    ph = res.get('phase') or dict(ok=False, reason="not available")
    opts = ["DIN 45 452", "Parabolic", "Manual"] + (["Phase null"] if ph['ok'] else [])
    if st.session_state.get(kmode) not in opts:
        st.session_state[kmode] = "DIN 45 452"
    sel = st.radio("Null used for the SRA calculation", opts, horizontal=True,
                   key=kmode, help="The DIN interpolation and the parabola can both miss when the null is very sharp or "
                                   "the curve is asymmetric. Choose Manual and type the angle you read from the plot. "
                                   "Phase null (1 kHz track only) is the angle where the VTA part of the distortion "
                                   "crosses zero, see the note below the plot.")
    if sel == "Manual":
        null_used = float(st.number_input("Manual null (\u00b0)", 3.0, 40.0, step=0.05, format="%.2f", key=kval))
    elif sel == "Parabolic":
        null_used = float(res['vta_interp'])
    elif sel == "Phase null":
        null_used = float(ph['null'])
    else:
        null_used = float(res['vta_din'])
    st.session_state.setdefault("nulls", {})[int(round(res['f_sum'] / 100.0))] = dict(
        sum=float(res['f_sum']), f_low=float(res['f_low']), f_high=float(res['f_high']),
        null=null_used, file=file_key, name=uploaded.name,
        angles=[float(r['angle']) for r in res['results']],
        im=[100.0 * 10 ** (r['rel_avg'] / 20.0) for r in res['results']])

    if ph['ok']:
        c1, c2, c3, c4 = st.columns(4)
    else:
        c1, c2, c3 = st.columns(3)
    c1.metric("DIN 45 452 VTA", f"{res['vta_din']:.1f}\u00b0")
    c2.metric("Parabolic VTA", f"{res['vta_interp']:.1f}\u00b0")
    c3.metric("Minimum band", f"{res['vta_band']}\u00b0")
    if ph['ok']:
        _pd = ph['null'] - res['vta_din']
        c4.metric("Phase null", f"{ph['null']:.1f}\u00b0",
                  f"{_pd:+.1f}\u00b0 vs DIN" + (f", \u00b1{ph['sd']:.1f}\u00b0" if ph['sd'] == ph['sd'] else ""),
                  delta_color="off",
                  help="Where the VTA part of the intermodulation crosses zero, found from the phase of the f1+f2 "
                       "product. 1 kHz track only. The scatter is from the spread between the 1-second windows.")
        if abs(_pd) > 1.0:
            st.warning(f"The phase null ({ph['null']:.1f}\u00b0) and the DIN null ({res['vta_din']:.1f}\u00b0) differ by "
                       f"{abs(_pd):.1f}\u00b0. The IM minimum is then broad or asymmetric, or the SRA / tracing part is "
                       f"large. Look at the plot and the per-band table before trusting either.")

    _dev_lo = abs(res['f_low']  / f_low_nom  - 1) * 100
    _dev_hi = abs(res['f_high'] / f_high_nom - 1) * 100
    if max(_dev_lo, _dev_hi) > 4.0:
        st.warning(
            f"Detected tones {res['f_low']:.1f} + {res['f_high']:.1f} Hz are "
            f"{max(_dev_lo, _dev_hi):.1f} % away from the selected record "
            f"({f_low_nom:g} + {f_high_nom:g} Hz). Check that the right record / "
            f"tone pair is selected, or use Auto-detect."
        )

    if len(band_angles) != res['n_bands']:
        st.warning(
            f"Detected {res['n_bands']} bands but {len(band_angles)} angles were "
            f"configured. Adjust the detection threshold / minimum duration in "
            f"Advanced settings if this doesn't look right."
        )

    fig = plot_results(res, plot_title="DIN 45 452 \u2014 VTA Intermodulation Curve",
                        description=description, wav_name=uploaded.name,
                        f_low_nom=f_low_nom, f_high_nom=f_high_nom, record_name=record_name,
                        phase_panel=bool(ph['ok']))
    if sel != "DIN 45 452":
        fig.axes[0].axvline(null_used, color='#ff8c00', lw=1.8, ls='--', zorder=7)
        fig.axes[0].text(null_used, fig.axes[0].get_ylim()[1], f" {sel.lower()} null {null_used:.2f}\u00b0 (used for SRA)",
                         color='#ff8c00', va='top', ha='left', fontsize=9, zorder=7)
    if ph['ok']:
        fig.axes[0].axvline(ph['null'], color='#e040fb', lw=1.4, ls='-.', zorder=6)
        fig.axes[0].text(ph['null'], fig.axes[0].get_ylim()[0], f" phase null {ph['null']:.1f}\u00b0", color='#e040fb',
                         va='bottom', ha='left', fontsize=9, zorder=7)
    st.pyplot(fig, width='stretch')
    if ph['ok']:
        st.caption("Phase null: the distortion product f1+f2 has a part that reverses sign when the cartridge VTA passes "
                   "the recording angle (the VTA mismatch) and a part that does not (tracing and SRA). The phase null is "
                   "the angle where the reversing part is zero. It is found from the vertical (L\u2212R) signal, with the "
                   "direction of the reversing part taken from the data, so RIAA or other filtering in the recording "
                   "chain does not matter. The yellow curve is the reversing part against band angle. A second VTA value "
                   "for comparison with the DIN and parabolic values, and it can be chosen for the SRA calculation "
                   "(1 kHz track only).")

    with st.expander("Per-band measurement table"):
        _t = _hz_label(res['f_low'])
        _s = _hz_label(res['f_sum'])
        st.dataframe(
            [{
                "Band angle (\u00b0)": r["angle"],
                f"{_t} L (dB)": round(r["f370_L"], 1),
                f"{_t} R (dB)": round(r["f370_R"], 1),
                f"{_s} L (dB)": round(r["f1k_L"], 1),
                f"{_s} R (dB)": round(r["f1k_R"], 1),
                "rel L (dB)":    round(r["rel_L"], 1),
                "rel R (dB)":    round(r["rel_R"], 1),
                "rel avg (dB)":  round(r["rel_avg"], 1),
                **({"phase: VTA part (%)": round(float(ph['vta_part'][k_]), 3),
                    "phase: SRA/tracing part (%)": round(float(ph['other_part'][k_]), 3)} if ph['ok'] else {}),
            } for k_, r in enumerate(res["results"])],
            width='stretch', hide_index=True,
        )

    with st.expander("Analysis log"):
        st.code("\n".join(log_lines))

    png_buf = io.BytesIO()
    fig.savefig(png_buf, format="png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    st.download_button("Download plot as PNG", data=png_buf.getvalue(),
                        file_name=f"din45452_vta_curve_{int(round(res['f_sum']))}Hz.png", mime="image/png",
                        key=f"png_{tag}")


if auto:
    with st.spinner("Looking for the test bands..."):
        try:
            parts, part_log = run_parts(uploaded, file_key, band_thresh_db, min_band_duration, skip_edges)
        except Exception as e:
            st.error(f"Could not read the file: {e}")
            st.stop()
    with st.expander("Band search log"):
        st.code("\n".join(part_log))
    if not parts:
        st.error("No two-tone bands found. Check the detection threshold in Advanced settings, or pick a record and "
                 "tone pair by hand.")
        st.stop()
    st.success("Found " + "; ".join(f"**{p['name']}**: tones {p['f_low_nom']:.0f} + {p['f_high_nom']:.0f} Hz, "
                                    f"{len(p['bands'])} bands, {p['bands'][0][0]:.0f}\u2013{p['bands'][-1][1]:.0f} s"
                                    for p in parts))
    tabs = st.tabs([f"{p['name']}  ({p['f_low_nom']:.0f} + {p['f_high_nom']:.0f} Hz)" for p in parts]) if len(parts) > 1 else [st.container()]
    for k_, (tb, p) in enumerate(zip(tabs, parts)):
        with tb:
            with st.spinner(f"Analysing {p['name']}..."):
                try:
                    res, log_lines = run_analysis(
                        uploaded, file_key, tuple(band_angles), p['f_low_nom'], p['f_high_nom'],
                        band_thresh_db, min_band_duration, skip_edges, channel,
                        tuple(tuple(b) for b in p['bands']), riaa)
                except Exception as e:
                    st.error(f"Analysis of {p['name']} failed: {e}")
                    continue
            render_result(res, log_lines, p['f_low_nom'], p['f_high_nom'], p['name'], f"p{k_}")
else:
    with st.spinner("Analysing bands..."):
        try:
            res, log_lines = run_analysis(
                uploaded, file_key, tuple(band_angles),
                f_low_nom, f_high_nom,
                band_thresh_db, min_band_duration, skip_edges, channel, None, riaa,
            )
        except Exception as e:
            st.error(f"Analysis failed: {e}")
            st.stop()
    render_result(res, log_lines, f_low_nom, f_high_nom, record_name, "single")

sra_section()
