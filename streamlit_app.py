"""
DIN 45 452 — VTA Analyser — Streamlit app
════════════════════════════════════════════════════════════════════════════
Upload a WAV recording of the DIN 45 452 Part II test bands (A8-A14, 370 Hz
+ 630 Hz tones) and get the interpolated VTA both via the official DIN
formula and a parabolic fit.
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
    DEFAULT_BAND_ANGLES, DEFAULT_F_LOW_NOM, DEFAULT_F_HIGH_NOM,
    DEFAULT_BAND_THRESH_DB, DEFAULT_MIN_BAND_DURATION, DEFAULT_SKIP_EDGES,
)

st.set_page_config(page_title="DIN 45 452 VTA Analyser", page_icon="🎧", layout="wide")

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


def plot_results(res: dict, plot_title: str, description: str, wav_name: str):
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
    ax.set_ylabel('1 kHz IM  (%  re 370 Hz tone)', color=LIGHT, fontsize=12)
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
                 f'DIN 45 452 Part II  \u2014  bands 6\u00b0 to 30\u00b0',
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
#  UI
# ─────────────────────────────────────────────────────────────────────────────

st.title("🎧 DIN 45 452 — VTA Analyser")
st.caption(
    "Measures Vertical Tracking Angle from a DIN 45 452 Part II test-record "
    "recording (bands A8\u2013A14, 370 Hz + 630 Hz tones, 1 kHz sum "
    "intermodulation product). VTA is interpolated both via the official "
    "DIN formula (linear %) and a parabolic fit for comparison."
)

with st.sidebar:
    st.header("Upload")
    uploaded = st.file_uploader("DIN 45 452 WAV recording", type=["wav"])

    st.header("Setup notes")
    description = st.text_input("Cartridge / setup description", value="")

    channel = st.radio("Channel to report", options=["both", "L", "R"], index=0,
                        format_func=lambda c: {"both": "Both (average)", "L": "Left", "R": "Right"}[c])

    with st.expander("Advanced settings (defaults match DIN 45 452 Part II)"):
        band_angles_str = st.text_input(
            "Band angles (\u00b0, comma-separated)",
            value=", ".join(str(a) for a in DEFAULT_BAND_ANGLES),
        )
        f_low_nom  = st.number_input("Low tone (Hz)", value=float(DEFAULT_F_LOW_NOM), step=1.0)
        f_high_nom = st.number_input("High tone (Hz)", value=float(DEFAULT_F_HIGH_NOM), step=1.0)
        band_thresh_db = st.number_input("Band detection threshold (dBFS)",
                                          value=float(DEFAULT_BAND_THRESH_DB), step=1.0)
        min_band_duration = st.number_input("Minimum band duration (s)",
                                             value=float(DEFAULT_MIN_BAND_DURATION), step=0.5)
        skip_edges = st.number_input("Skip edges of each band (s)",
                                      value=float(DEFAULT_SKIP_EDGES), step=0.1)

    st.divider()
    st.caption(
        "Record all 7 Part II bands (6\u00b0, 10\u00b0, 14\u00b0, 18\u00b0, 22\u00b0, 26\u00b0, 30\u00b0) "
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

log_lines = []
audio_bytes = io.BytesIO(uploaded.getvalue())

with st.spinner("Analysing bands..."):
    try:
        res = analyse(
            audio_bytes,
            band_angles=band_angles,
            f_low_nom=f_low_nom,
            f_high_nom=f_high_nom,
            band_thresh_db=band_thresh_db,
            min_band_duration=min_band_duration,
            skip_edges=skip_edges,
            channel=channel,
            log=log_lines.append,
        )
    except Exception as e:
        st.error(f"Analysis failed: {e}")
        st.stop()

# ── Headline results ─────────────────────────────────────────────────────
c1, c2, c3 = st.columns(3)
c1.metric("DIN 45 452 VTA", f"{res['vta_din']:.1f}\u00b0")
c2.metric("Parabolic VTA", f"{res['vta_interp']:.1f}\u00b0")
c3.metric("Minimum band", f"{res['vta_band']}\u00b0")

if len(band_angles) != res['n_bands']:
    st.warning(
        f"Detected {res['n_bands']} bands but {len(band_angles)} angles were "
        f"configured. Adjust the detection threshold / minimum duration in "
        f"Advanced settings if this doesn't look right."
    )

fig = plot_results(res, plot_title="DIN 45 452 \u2014 VTA Intermodulation Curve",
                    description=description, wav_name=uploaded.name)
st.pyplot(fig, use_container_width=True)

with st.expander("Per-band measurement table"):
    st.dataframe(
        [{
            "Band angle (\u00b0)": r["angle"],
            "370 Hz L (dB)": round(r["f370_L"], 1),
            "370 Hz R (dB)": round(r["f370_R"], 1),
            "1 kHz L (dB)":  round(r["f1k_L"], 1),
            "1 kHz R (dB)":  round(r["f1k_R"], 1),
            "rel L (dB)":    round(r["rel_L"], 1),
            "rel R (dB)":    round(r["rel_R"], 1),
            "rel avg (dB)":  round(r["rel_avg"], 1),
        } for r in res["results"]],
        use_container_width=True, hide_index=True,
    )

with st.expander("Analysis log"):
    st.code("\n".join(log_lines))

png_buf = io.BytesIO()
fig.savefig(png_buf, format="png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
st.download_button("Download plot as PNG", data=png_buf.getvalue(),
                    file_name="din45452_vta_curve.png", mime="image/png")
