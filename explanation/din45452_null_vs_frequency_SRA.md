# Why the DIN 45 452 null moves with frequency, and what it says about the stylus rake angle

Measured on a DIN 45 452 test record, the best VTA from the 5 kHz bands (Part I) is reported to be lower, with a shallower curve, than the best VTA from the 1 kHz bands (Part II). Here the offset is about 5° (21° at 1 kHz, 16° at 5 kHz). A groove model with a rigid line-contact stylus reproduces this, and it explains it as a stylus rake angle (SRA) effect. From the two null angles the model gives an estimate of the SRA.



## 1. The observation

This is not a new finding. Reviews of the early 1980s (*High Fidelity*, 1981, "Enter the Stylus Rake Angle", and *Audio*, 1981, "More Than One Vertical Tracking Angle") report that the high-frequency null is shallower and lies at another angle than the 1 kHz null, and attribute it mainly to SRA and tip shape. A 1964 RCA/AES paper already noted that the minima of different distortion measures do not fall at the same tracking angle. What I wanted was a way to test that explanation numerically, and to turn it into a number.



## 2. What the DIN test measures

**Recording.** Record the test record through a flat (bypass) phono stage, not RIAA-equalised. RIAA weights each frequency differently, so the tones and the sum product are scaled differently and the IM percentages and null angles come out wrong.

Each band of the record carries two tones (Part II: 370 + 630 Hz, Part I: 1850 + 3150 Hz) cut with vertical (depth) modulation at a different recording angle: 6°, 10°, … 30°. The playback chain measures the sum product (1000 Hz or 5000 Hz) relative to the lower tone, with both channels in anti-phase and no playback equalisation. The angle with the lowest product is the best match. The angle is interpolated between the lowest band A and its lower neighbour B with the DIN formula, **angle = δ_A ± 4° × A/(A+B)**, using linear % values, not dB.



## 3. The groove model

The model is the one in my SRA/VTA emulator. Each groove wall is a plane at 45°. The stylus is rigid, with a 2.5 µm ridge radius across the groove and a contact line of length L along the wall (about 38 µm for a MicroRidge or MicroLine). At every instant the stylus sits at the lowest point it can reach without penetrating the wall. Two playback errors are included, both in the exact tangent form (playback minus cut):


- **VTA error** tilts the stylus motion axis. A vertical excursion also moves the stylus forward along the groove, by (tan VTA_play − tan VTA_cut) times the excursion. This is a phase modulation of the high tone by the low tone, which gives the sum and difference products.
- **SRA error** tilts the contact line. Its lower end sits a distance w = L·cos45°·(tan(SRA_play − 90°) − tan(SRA_cut − 90°)) ahead of its upper end, which acts like extra tracing width.



## 4. Two terms that behave differently

In the model the sum product has two contributions that are 90° out of phase:


- the **VTA term**, proportional to the VTA error and *independent of frequency* (about 0.36 % per degree here), in quadrature;
- the **tracing and SRA term**, a fixed in-phase offset that *grows with frequency* and with the SRA error.

Because they are in quadrature, they add as a vector. If the SRA is matched, the in-phase offset is constant while the VTA is swept, and the null stays exactly at the cut VTA at every frequency. Only the floor is higher at 5 kHz (the shallower curve), see the left panels of figures 1 and 2.


![Figure 1. The sum product drawn as a vector. Left: SRA held at the cut SRA; both frequencies give a vertical line and the closest point to the origin (the null) is at the cut VTA, 21°. Right: with SRA = VTA + 77° the in-phase part changes along the curve and the closest point moves, much more at 5 kHz.](fig1_vector.png)

*Figure 1. The sum product drawn as a vector. Left: SRA held at the cut SRA; both frequencies give a vertical line and the closest point to the origin (the null) is at the cut VTA, 21°. Right: with SRA = VTA + 77° the in-phase part changes along the curve and the closest point moves, much more at 5 kHz.*


![Figure 2. IM sum product versus playback VTA from the groove model (cut VTA 21°, 38 µm contact line, 2.5 µm ridge). Left: SRA matched, so the two nulls coincide and only the floor differs. Right: SRA = VTA + 77° (+6° SRA error at 21°): the 1 kHz null is at 20.2° and the 5 kHz null at 15.9°, and its curve is shallower.](fig2_im_vs_vta.png)

*Figure 2. IM sum product versus playback VTA from the groove model (cut VTA 21°, 38 µm contact line, 2.5 µm ridge). Left: SRA matched, so the two nulls coincide and only the floor differs. Right: SRA = VTA + 77° (+6° SRA error at 21°): the 1 kHz null is at 20.2° and the 5 kHz null at 15.9°, and its curve is shallower.*



## 5. Why the null moves: SRA and VTA are not independent

On a cartridge with a stylus fixed to the cantilever, a VTA change at the arm also changes the SRA by the same angle: SRA = VTA + X, where X is a property of the cartridge. So when the VTA is swept, the SRA error changes with it, and so does the in-phase term. It is smallest at the VTA where the SRA equals the cut SRA. The null is the closest point of the curve to the origin, so it is pulled toward that VTA. The in-phase term grows with frequency, so the pull is stronger at 5 kHz than at 1 kHz. If the SRA is above the cut SRA the pull is toward lower VTA, which is the direction measured on real records.


![Figure 3. Null angle versus sum frequency for different SRA errors. With zero SRA error the null does not depend on frequency.](fig3_null_vs_freq.png)

*Figure 3. Null angle versus sum frequency for different SRA errors. With zero SRA error the null does not depend on frequency.*

With the cut VTA at 21°, a +6° SRA error at the 1 kHz null gives 20.2° at 1 kHz and 15.9° at 5 kHz, which matches my measurement. Close to 0.7° of null shift between 1 and 5 kHz is produced per degree of SRA error. At very high frequency the null approaches the VTA where the SRA is matched.



## 6. The stylus shape matters

The shift needs a contact line. In the model, the same +6° SRA error gives almost no shift for a stylus without a contact line, and the shift grows with the line length. That fits the 1981 observation that conical styli have nulls that agree more closely, and that elliptical and line-contact styli are more SRA-sensitive.


![Figure 4. The same +6° SRA error with different contact line lengths. The shift needs a contact line; the longer it is, the larger the shift.](fig4_stylus_shape.png)

*Figure 4. The same +6° SRA error with different contact line lengths. The shift needs a contact line; the longer it is, the larger the shift.*



## 7. From two nulls to the SRA

The two measured nulls fix two unknowns: the cut VTA of the record and X. The model is fitted to both. The SRA at the 1 kHz null is then VTA + X. The software does this in about 20 seconds (the web app and the PC script).

**Worked example.** Nulls 21.0° (1 kHz) and 16.0° (5 kHz) give X = 77.1°, a fitted cut VTA of 21.9°, and an SRA at the 1 kHz null of 98.1°. Against an assumed cut SRA of 92° that is an SRA error of +6.1°. The two nulls would coincide at a VTA of 14.9°, where the SRA equals the cut SRA. A 0.3° uncertainty in each null gives about ±0.6° in the SRA error.


![Figure 5. Worked example: measured nulls 21.0° (1 kHz) and 16.0° (5 kHz) fitted with the model.](fig5_example_fit.png)

*Figure 5. Worked example: measured nulls 21.0° (1 kHz) and 16.0° (5 kHz) fitted with the model.*



### A real measurement

Both tracks of a DIN 45 452 test record were played with a JVC AT540ML without touching the arm or cartridge between them. The 1 kHz track (361 + 632 Hz) gave a DIN null of **20.16°** and the 5 kHz track (1831 + 3136 Hz) a null of **16.05°**, a shift of 4.1°. Fitting the groove model (38 µm contact line, assumed cut SRA 92°) to the two nulls gives X = 76.9°, a cut VTA of 20.9° and an SRA of 97.0° at the 1 kHz null, which is **+5.0°** above the cut SRA. The two nulls would meet at a VTA of about 15.1°, where the SRA equals the cut SRA.

![Figure 6. A real measurement: JVC AT540ML, no adjustments between the two tracks. Left: the measured IM of the seven bands (dots, dotted line) and the groove model (solid lines) fitted to the two measured nulls. Right: null angle versus sum frequency; the diamonds are the two measured nulls.](fig6_jvc_measured.png)

Only the two null angles are taken from the recording. The model curves in the left panel are drawn without any scaling. They follow the measured bands well at 1 kHz, where the measured IM is somewhat higher than the model, about 15 to 25 % near the null. At 5 kHz the shape and the position of the minimum agree and the model is shallower than the real curve in the middle: the measured floor near the null is about 3.1 %, the model gives about 1.8 %. The extra floor can come from tracing distortion beyond this rigid-stylus model, from vinyl compliance or from noise. It does not move the null, which is read from the shape on both sides. The ±0.3° uncertainty of each null corresponds to about ±0.6° in the SRA error.

## 8. Limits, and how to test it


- The stylus is rigid and the vinyl is not: real compliance and other effects are not included, so the model's mismatch terms are upper bounds.
- The absolute SRA depends on the cut SRA of the test record, which I assumed to be the standard 92°. The SRA error and the null shift do not depend on it, but X and the SRA move degree for degree with it.
- The result also depends on the contact line length, the ridge radius, the radius and the level of the test bands. These are inputs in the software.
- The model shows that an SRA effect *can* give the observed size and direction of the shift. It does not exclude other explanations, for example the cantilever twisting that was proposed in 1981.

Predictions that can be checked with a record player: (a) changing the arm height should move the 5 kHz null much more than the 1 kHz null, because it moves VTA and SRA together; (b) a stylus without a contact line, such as a conical one, should give nulls that lie much closer; (c) the SRA from the model should agree with a direct SRA measurement made with a mirror or gauge.



## Software

Both are in the DIN 45 452 VTA Analyser (GitHub: balle-clorin/din-45452-vta-analyser): the web app has a new section *Stylus rake angle (SRA) from the null shift*, and the PC script is `din_45452_vta_analyzer_R9.py`. Licence: PolyForm Noncommercial 1.0.0.
