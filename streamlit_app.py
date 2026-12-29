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

from din45452_core import (
    analyse, parabola_curve,
    DEFAULT_BAND_ANGLES,
    DEFAULT_BAND_THRESH_DB, DEFAULT_MIN_BAND_DURATION, DEFAULT_SKIP_EDGES,
)

st.set_page_config(page_title="DIN 45 452 VTA Analyser", page_icon="🎧", layout="wide")

# Test-record presets: (nominal low tone Hz, nominal high tone Hz, short name).
# The nominal values only tell the analyser where to look; the actual tone
# frequencies (turntable speed error) are found automatically within +-5 %.
RECORD_PRESETS = {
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
                 f_low_nom: float, f_high_nom: float, record_name: str):
    angles     = res['angles']
    rel_L      = res['rel_L']
    rel_R      = res['rel_R']
    rel_avg    = res['rel_avg']
    fit_coeffs = res['fit_coeffs']

    ang_fine = np.linspace(angles[0], angles[-1], 200)
    fit_fine = parabola_curve(ang_fine, fit_coeffs)

    fig, ax = plt.subplots(figsize=(10, 6))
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
    plt.subplots_adjust(bottom=0.22)

    vta_din    = res['vta_din']
    vta_interp = res['vta_interp']
    delta_A    = res['din_delta_A']
    delta_B    = res['din_delta_B']
    level_A    = res['din_level_A']
    level_B    = res['din_level_B']
    sign_str   = res['din_sign_str']
    formula    = (f'{delta_A:.0f}\u00b0 {sign_str} 4\u00b0\u00d7'
                  f'({level_A:.4f} / ({level_A:.4f} + {level_B:.4f}))')

    strip_bg = FancyBboxPatch(
        (0.04, 0.03), 0.92, 0.13,
        boxstyle='round,pad=0.01',
        linewidth=1.5, edgecolor='#444466',
        facecolor='#0d1b2a', alpha=0.95,
        transform=fig.transFigure, zorder=5, clip_on=False,
    )
    fig.add_artist(strip_bg)

    LX, VX = 0.38, 0.41
    Y1, Y2 = 0.155, 0.068

    fig.text(LX, Y1, 'DIN 45 452 VTA :', ha='right', va='center',
              transform=fig.transFigure, fontsize=11, fontweight='bold',
              color=WHITE, fontfamily='monospace', zorder=6)
    fig.text(VX, Y1, f'{vta_din:.1f}\u00b0', ha='left', va='center',
              transform=fig.transFigure, fontsize=16, fontweight='bold',
              color=GOLD, fontfamily='monospace', zorder=6)

    fig.text(LX, Y2, 'Parabolic VTA  :', ha='right', va='center',
              transform=fig.transFigure, fontsize=11, fontweight='bold',
              color=WHITE, fontfamily='monospace', zorder=6)
    fig.text(VX, Y2, f'{vta_interp:.1f}\u00b0', ha='left', va='center',
              transform=fig.transFigure, fontsize=16, fontweight='bold',
              color=CYAN, fontfamily='monospace', zorder=6)

    fig.text(0.56, 0.112, '\u2502', ha='center', va='center',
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


# ─────────────────────────────────────────────────────────────────────────────
#  ANALYSIS (cached)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False, max_entries=4)
def run_analysis(_uploaded, file_key, band_angles, f_low_nom, f_high_nom,
                 band_thresh_db, min_band_duration, skip_edges, channel):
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
    )
    _release_memory()
    return res, log_lines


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
#  UI
# ─────────────────────────────────────────────────────────────────────────────

st.title("🎧 DIN 45 452 — VTA Analyser")
st.caption(
    "Measures Vertical Tracking Angle from a DIN 45 452 test-record recording "
    "(Part II: 370 + 630 Hz tones, 1 kHz sum product; Part I: 1850 + 3150 Hz "
    "tones, 5 kHz sum product; or custom tones). VTA is interpolated both via "
    "the official DIN formula (linear %) and a parabolic fit for comparison."
)

with st.sidebar:
    st.header("Upload")
    uploaded = st.file_uploader("DIN 45 452 WAV recording", type=["wav"])

    st.header("Test record")
    record_choice = st.selectbox("Record / tone pair", options=list(RECORD_PRESETS.keys()), index=0)
    preset = RECORD_PRESETS[record_choice]
    if preset is None:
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
        "as one continuous WAV, flat/bypass phono preamp (no RIAA), both channels."
    )

if uploaded is None:
    st.info("Upload a WAV file in the sidebar to begin.")
    st.stop()

try:
    band_angles = [int(a.strip()) for a in band_angles_str.split(",") if a.strip()]
except ValueError:
    st.error("Band angles must be a comma-separated list of integers, e.g. 6, 10, 14, 18, 22, 26, 30")
    st.stop()

if f_high_nom <= f_low_nom:
    st.error("F2 (high tone) must be higher than F1 (low tone).")
    st.stop()

file_key = f"{uploaded.name}|{uploaded.size}|{getattr(uploaded, 'file_id', '')}"

with st.spinner("Analysing bands..."):
    try:
        res, log_lines = run_analysis(
            uploaded, file_key, tuple(band_angles),
            f_low_nom, f_high_nom,
            band_thresh_db, min_band_duration, skip_edges, channel,
        )
    except Exception as e:
        st.error(f"Analysis failed: {e}")
        st.stop()

# ── Headline results ─────────────────────────────────────────────────────
c1, c2, c3 = st.columns(3)
c1.metric("DIN 45 452 VTA", f"{res['vta_din']:.1f}\u00b0")
c2.metric("Parabolic VTA", f"{res['vta_interp']:.1f}\u00b0")
c3.metric("Minimum band", f"{res['vta_band']}\u00b0")

_dev_lo = abs(res['f_low']  / f_low_nom  - 1) * 100
_dev_hi = abs(res['f_high'] / f_high_nom - 1) * 100
if max(_dev_lo, _dev_hi) > 4.0:
    st.warning(
        f"Detected tones {res['f_low']:.1f} + {res['f_high']:.1f} Hz are "
        f"{max(_dev_lo, _dev_hi):.1f} % away from the selected record "
        f"({f_low_nom:g} + {f_high_nom:g} Hz). Check that the right record / "
        f"tone pair is selected, or use Custom frequencies."
    )

if len(band_angles) != res['n_bands']:
    st.warning(
        f"Detected {res['n_bands']} bands but {len(band_angles)} angles were "
        f"configured. Adjust the detection threshold / minimum duration in "
        f"Advanced settings if this doesn't look right."
    )

fig = plot_results(res, plot_title="DIN 45 452 \u2014 VTA Intermodulation Curve",
                    description=description, wav_name=uploaded.name,
                    f_low_nom=f_low_nom, f_high_nom=f_high_nom, record_name=record_name)
st.pyplot(fig, width='stretch')

with st.expander("Per-band measurement table"):
    _t = _hz_label(f_low_nom)
    _s = _hz_label(f_low_nom + f_high_nom)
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
        } for r in res["results"]],
        width='stretch', hide_index=True,
    )

with st.expander("Analysis log"):
    st.code("\n".join(log_lines))

png_buf = io.BytesIO()
fig.savefig(png_buf, format="png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close(fig)
st.download_button("Download plot as PNG", data=png_buf.getvalue(),
                    file_name="din45452_vta_curve.png", mime="image/png")
