# Why the DIN 45 452 null moves with frequency, and what it says about the stylus rake angle

Measured on a DIN 45 452 test record, the best VTA from the 5 kHz bands (Part I) is lower, with a shallower curve, than the best VTA from the 1 kHz bands (Part II). Here the offset is about 4 to 5° (20.2° at 1 kHz, 16.0° at 5 kHz). A groove model with a rigid line-contact stylus reproduces this, and it explains it as a stylus rake angle (SRA) error. From the two null angles the model gives the SRA error, and from an assumed cut X of the record it gives the cartridge SRA.



## 1. The observation

This is not a new finding. Reviews of the early 1980s (*High Fidelity*, 1981, "Enter the Stylus Rake Angle", and *Audio*, 1981, "More Than One Vertical Tracking Angle") report that the high-frequency null is shallower and lies at another angle than the 1 kHz null, and attribute it mainly to SRA and tip shape. A 1964 RCA/AES paper already noted that the minima of different distortion measures do not fall at the same tracking angle. What I wanted was a way to test that explanation numerically, and to turn it into a number.



## 2. What the DIN test measures

**Recording.** A flat recording (bypass phono stage) is preferred. If the file was recorded through a normal RIAA phono preamp, choose *RIAA-equalised* in the app (or set `RIAA = True` in the PC script) and the inverse RIAA curve is applied to the file first. RIAA scales the tones and the sum product by different factors, but the same factor for every band of a track, so the null angles barely change; the IM percentages and the model fit do. Any deviation of the preamp from the exact RIAA curve goes straight into the IM percentages, and an extra rumble (IEC) filter or tone controls are not corrected.

Each band of the record carries two tones (Part II: 370 + 630 Hz, Part I: 1850 + 3150 Hz) cut with vertical (depth) modulation at a different recording angle, the band angle: 6°, 10°, … 30°. The cartridge stays where it is. The playback chain measures the sum product (1000 Hz or 5000 Hz) relative to the lower tone, with both channels in anti-phase and no playback equalisation. The band with the lowest product is the best match to the VTA of the cartridge. The angle is interpolated between the lowest band A and its neighbour B with the DIN formula, **angle = δ_A ± 4° × A/(A+B)**, using linear % values, not dB. For a very sharp null with equal neighbours that formula can lean to one side; a parabola, or reading the angle by eye, is then more reliable.



**Phase null (1 kHz track only).** The IM minimum is not the only way to find the null. A second way uses the *phase* of the f1+f2 product relative to the two tones.

A second-order product can be added to a sine wave in two different phases. In the first, the positive peak gets taller and the negative peak shallower, or the other way round: the *peak-height phase*. In the second, the wave leans to one side, with one peak earlier and the rise faster than the fall, but the two peaks are equally tall: the *skew phase*. A VTA mismatch acts in the peak-height phase. Which peak is taller flips when the cartridge VTA passes the recording angle, and the two peaks are equal at the null. The order of the peaks never swaps. Tracing distortion and an SRA error act mainly in the skew phase, and that part does not change sign at the null. The same holds for the f1+f2 product of two tones, and it is the idea behind comparing positive and negative peak velocities of a vertical signal.

The app measures the complex f1+f2 product, relative to the two tones, in 1-second windows of the vertical (L−R) signal, and averages it for each band. Its two components correspond to the two phases above. The app does not assume which is which. It takes the direction along which the band values move with the band angle, the part that changes sign, from the data itself, so the phase response of the recording chain (a phono stage, RIAA, filters) drops out. The angle where that part is zero is the phase null. On the 1 kHz track, where the SRA part is small, it agrees with the DIN null to a few tenths of a degree on three recordings. It is shown as a fourth value *Phase null*, with a yellow curve of the reversing part against band angle beside the IM curve. It is a second VTA value for comparison, and it can be chosen as the 1 kHz null for the SRA calculation. It is not shown for the 5 kHz track: there the skew part is large, a small error in the direction moves the result by degrees, and the direction cannot be calibrated from the recording. The second harmonic of the single tones is not used either: on the test records it carries about 1 % that does not depend on VTA, so it has no clean zero.

## 3. The groove model

The model is the one in my SRA/VTA emulator. Each groove wall is a plane at 45°. The stylus is rigid, with a 2.5 µm ridge radius across the groove and a contact line of length L along the wall (about 38 µm for a MicroRidge or MicroLine). At every instant the stylus sits at the lowest point it can reach without penetrating the wall. Two errors are included, both in the exact tangent form (cartridge minus cut):


- **VTA error** tilts the stylus motion axis against the cut. A vertical excursion also moves the stylus forward along the groove, by (tan VTA_play − tan VTA_cut) times the excursion. This is a phase modulation of the high tone by the low tone, which gives the sum and difference products.
- **SRA error** tilts the contact line. Its lower end sits a distance w = L·cos45°·(tan(SRA_play − 90°) − tan(SRA_cut − 90°)) ahead of its upper end, which acts like extra tracing width.



## 4. Two terms that behave differently

In the model the sum product has two contributions that are 90° out of phase:


- the **VTA term**, proportional to the VTA error and *independent of frequency* (about 0.36 % per degree here), in quadrature;
- the **tracing and SRA term**, a fixed in-phase offset that *grows with frequency* and with the SRA error.

Because they are in quadrature, they add as a vector. If the SRA error is held at zero while the angle is swept, the in-phase offset is constant and the null stays exactly where the VTA error is zero, at every frequency. Only the floor is higher at 5 kHz (the shallower curve), see the left panels of figures 1 and 2.


![Figure 1. The sum product drawn as a vector, band angles marked on the curves. Left: SRA error zero; both frequencies give a vertical line and the closest point to the origin (the null) is at the cartridge VTA, 21°. Right: with an SRA error of −6° at the cartridge VTA the in-phase part changes along the curve and the closest point moves, much more at 5 kHz.](fig1_vector.png)

*Figure 1. The sum product drawn as a vector, band angles marked on the curves. Left: SRA error zero; both frequencies give a vertical line and the closest point to the origin (the null) is at the cartridge VTA, 21°. Right: with an SRA error of −6° at the cartridge VTA the in-phase part changes along the curve and the closest point moves, much more at 5 kHz.*


![Figure 2. IM sum product versus band angle from the groove model (cartridge VTA 21°, 38 µm contact line, 2.5 µm ridge). Left: SRA error zero, so the two nulls coincide and only the floor differs. Right: SRA error −6° at the cartridge VTA: the 1 kHz null is at 20.3° and the 5 kHz null at 16.1°, and its curve is shallower.](fig2_im_vs_vta.png)

*Figure 2. IM sum product versus band angle from the groove model (cartridge VTA 21°, 38 µm contact line, 2.5 µm ridge). Left: SRA error zero, so the two nulls coincide and only the floor differs. Right: SRA error −6° at the cartridge VTA: the 1 kHz null is at 20.3° and the 5 kHz null at 16.1°, and its curve is shallower.*



## 5. Why the null moves: the cut SRA changes with the band angle

If the record is cut with the cutter head tilted, a band cut at a larger angle has both a larger cut VTA and a larger cut SRA. I assume that the cut SRA minus the cut VTA, the cut X, is the same for every band. For the DIN record I take 91° SRA at 15° VTA, so X = 76°. Then, with the cartridge fixed, a change from one band to the next changes the VTA error and the SRA error by the same amount: SRA error = VTA error + a constant. The constant is the SRA error at the band where the VTA error is zero.

So the in-phase term is not constant over the sweep. It is smallest at the band where the SRA error is zero. The null is the closest point of the curve to the origin, so it is pulled toward that band. The in-phase term grows with frequency, so the pull is stronger at 5 kHz than at 1 kHz. If the cartridge SRA is **below** the cut SRA, the pull is toward lower band angles, which is the direction measured. At very low frequency the null is at the cartridge VTA; the model extrapolates to this angle and it is a model estimate.

The model code tilts the cartridge, not the record, which runs the angle the other way round (a larger band angle is like a smaller playback VTA). The software converts this, and all the angles here are band angles.


![Figure 3. Null band angle versus sum frequency for different SRA errors. With zero SRA error the null does not depend on frequency.](fig3_null_vs_freq.png)

*Figure 3. Null band angle versus sum frequency for different SRA errors. With zero SRA error the null does not depend on frequency.*

With the cartridge VTA at 21°, an SRA error of −6° at the 1 kHz null gives about 20.3° at 1 kHz and 16.1° at 5 kHz. Close to 0.7° of null shift between 1 and 5 kHz is produced per degree of SRA error. At very high frequency the null approaches the band where the SRA error is zero.



## 6. The stylus shape matters

The shift needs a contact line. In the model, the same −6° SRA error gives almost no shift for a stylus without a contact line, and the shift grows with the line length. That fits the 1981 observation that conical styli have nulls that agree more closely, and that elliptical and line-contact styli are more SRA-sensitive.


![Figure 4. The same −6° SRA error with different contact line lengths. The shift needs a contact line; the longer it is, the larger the shift.](fig4_stylus_shape.png)

*Figure 4. The same −6° SRA error with different contact line lengths. The shift needs a contact line; the longer it is, the larger the shift.*



## 7. From two nulls to the SRA

The two measured nulls fix two unknowns: the VTA of the cartridge on the band-angle scale, and the SRA error. The model is fitted to both. The cut SRA at the 1 kHz null band is the band angle plus the cut X, and the cartridge SRA is that plus the SRA error. The software does this in about 20 seconds (the web app and the PC script).

**Worked example.** Nulls 21.0° (1 kHz) and 16.0° (5 kHz) give a cartridge VTA of 21.9°, an SRA error of −6.3° and a cartridge SRA of 90.7°, with a cut X of 76° (cut SRA 97.0° at the 21° band). The SRA error is zero at the 14.7° band. A 0.3° uncertainty in each null gives about ±0.6° in the SRA error.


![Figure 5. Worked example: measured nulls 21.0° (1 kHz) and 16.0° (5 kHz) fitted with the model.](fig5_example_fit.png)

*Figure 5. Worked example: measured nulls 21.0° (1 kHz) and 16.0° (5 kHz) fitted with the model.*



### A real measurement

Both tracks of a DIN 45 452 test record were played with a JVC AT540ML without touching the arm or cartridge between them. The 1 kHz track (361 + 632 Hz) gave a DIN null of **20.16°** and the 5 kHz track (1831 + 3136 Hz) a null of **16.05°**, a shift of 4.1°. Fitting the groove model (38 µm contact line, cut X 76°) to the two nulls gives a cartridge VTA of 20.9° (the 1 kHz null lies 0.7° below it), an SRA error of **−5.2°** (cut SRA 96.2° at the 20.2° band) and a cartridge SRA of **91.0°**. The SRA error is zero at the 15.0° band.

![Figure 6. A real measurement: JVC AT540ML, no adjustments between the two tracks. Left: the measured IM of the seven bands (dots, dotted line) and the groove model (solid lines) fitted to the two measured nulls. Right: null band angle versus sum frequency; the diamonds are the two measured nulls.](fig6_jvc_measured.png)

Only the two null angles are taken from the recording. The model curves in the left panel are drawn without any scaling. They follow the measured bands well at 1 kHz, where the measured IM is somewhat higher than the model, about 15 to 25 % near the null. At 5 kHz the shape and the position of the minimum agree and the model is shallower than the real curve in the middle: the measured floor near the null is about 3.1 %, the model gives about 1.8 %. The extra floor can come from tracing distortion beyond this rigid-stylus model, from vinyl compliance or from noise. It does not move the null, which is read from the shape on both sides. The ±0.3° uncertainty of each null corresponds to about ±0.6° in the SRA error.

## 8. Limits, and how to test it


- The stylus is rigid and the vinyl is not: real compliance and other effects are not included, so the model's mismatch terms are upper bounds.
- The SRA error does not depend on the assumed cut X. The cartridge SRA does, degree for degree. I assume 91° SRA at 15° VTA for the DIN record (cut X 76°) and that this relation holds for all bands; I have not verified either from a specification of the record.
- The sign of the SRA error rests on that assumption: that the cut SRA rises with the band angle. If the cut SRA were the same for all bands, the model gives no null shift at all.
- The result also depends on the contact line length, the ridge radius, the groove radius and the level of the test bands. The radius of each band (142 to 129 mm on the 5 kHz track, 116 to 103 mm on the 1 kHz track) and the peak velocity of 3.8 cm/s are built into the software.
- The model shows that an SRA error *can* give the observed size and direction of the shift. It does not exclude other explanations, for example the cantilever twisting that was proposed in 1981.

Predictions that can be checked with a record player: (a) changing the arm height should move the 5 kHz null much more than the 1 kHz null, because it moves VTA and SRA together; (b) a stylus without a contact line, such as a conical one, should give nulls that lie much closer; (c) the cartridge SRA from the model should agree with a direct SRA measurement made with a mirror or gauge.



## Software

Both are in the DIN 45 452 VTA Analyser (GitHub: balle-clorin/din-45452-vta-analyser): the web app has a section *Stylus rake angle (SRA) from the null shift*, and the PC script is `din_45452_vta_analyzer_R10.py`. Licence: PolyForm Noncommercial 1.0.0.
