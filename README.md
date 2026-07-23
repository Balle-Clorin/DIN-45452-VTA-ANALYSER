# DIN 45 452 — VTA Analyser (Streamlit)

Measures cartridge Vertical Tracking Angle (VTA) from a DIN 45 452 Part II
test record: bands A8–A14, each cut at a different vertical recording angle
(6°, 10°, 14°, 18°, 22°, 26°, 30°), carrying 370 Hz + 630 Hz tones together.
The 1 kHz sum intermodulation product (370+630 Hz) is measured in each band;
the angle that minimizes this IM product is the estimated VTA.

Two VTA estimates are reported:
- **DIN 45 452 VTA** — the official standard interpolation formula,
  `δ_A ± 4° × A/(A+B)`, applied to **linear percent** IM values (not dB).
- **Parabolic VTA** — a 3-point parabolic fit around the valley, for
  cross-check.

## Recording requirements

- All 7 Part II bands in one continuous WAV file, both channels.
- Flat/bypass phono preamp — **no RIAA** equalization.
- Reasonable gain, no clipping.

## Local setup

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploying to Streamlit Community Cloud

1. Push this folder to a new GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with
   GitHub, and click "New app".
3. Select the repository, branch (`main`), and set the main file path to
   `streamlit_app.py`.
4. Deploy. The app installs `requirements.txt` automatically.

## Files

- `din45452_core.py` — DSP/analysis engine (band detection, tone/IM
  measurement, DIN interpolation formula). No I/O side effects, importable.
- `streamlit_app.py` — Streamlit UI: file upload, sidebar settings, dark-
  themed plot, results table, PNG download.
- `requirements.txt` — pinned dependency floor for Streamlit Cloud.

## Notes

- Band auto-detection uses an RMS-threshold scan; if bands aren't detected
  correctly, adjust "Band detection threshold" and "Minimum band duration"
  in the Advanced settings expander.
- Tone frequencies are located by peak-search ±5% around 370/630 Hz to
  correct for turntable speed error; the actual detected frequencies (and
  implied speed error) are shown in the Analysis log expander.
