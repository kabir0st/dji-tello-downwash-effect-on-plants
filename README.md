# Downwash Effects of a DJI Tello on Potted Plants

Nano drones are well suited to close-range multispectral imaging (NDVI, NIR) of individual plants, but at that range the plant sits inside the rotor downwash. We hovered an 80 g DJI Tello 30 cm and 50 cm above 8 potted plants and measured the resulting leaf motion with optical flow.

▶ **Video:** https://www.youtube.com/watch?v=xyuoW6EibxE

![Perilla under a hovering Tello](docs/preview.gif)

## Key findings

- **Hovering set otherwise still plants in motion.** Leaf motion rose from the measurement's noise level (0.8 mm/s) to 24–35 mm/s (median of plants), and every plant moved more (8 of 8, p = 0.008). A desk fan alone produced 21 mm/s.
- **The plant outline changed about 11× more** over 0.1 s while the drone hovered (8 of 8 plants).
- **In side wind, the drone still roughly doubled leaf motion** (2.2–2.5×, every plant).
- **Hover height made no consistent difference** between 30 and 50 cm (4 of 8 plants moved more at 30 cm), although for some plants the actual height difference was smaller than planned.

A nano drone hovering this close therefore images a canopy that is moving and changing shape.

## Experimental setup

| | Fan off | Fan on |
|---|---|---|
| Reference (drone mounted above the plant, motors off) | ✓ | ✓ |
| Hover 30 cm | ✓ | ✓ |
| Hover 50 cm | ✓ | ✓ |

- **Plants:** perilla, burdock, lemon balm, calendula, wild strawberry, avocado, palledium, asparagus.
- **Wind:** a desk fan blowing from the side.
- **Cameras:** we filmed the runs with two cameras at once, giving 88 clips (48 from the drone, 10–20 s each; 40 from the phone, 3–17 s each; 8 runs have no phone clip). The drone camera gives the main results, and the phone checks them from a second angle.
  - The Tello's downward camera records 960 × 720 at about 30 fps, with telemetry at 10 Hz. We calibrated its focal length with a ChArUco board ([camera_calibration/](camera_calibration/)): 930.7 px, with 0.15 px RMS error over 70 images. Lens distortion is under 1 px over most of the frame, so we did not undistort the frames.
  - A Pixel 7a on a tripod filmed from the side at 60 fps, with a 50 mm ArUco marker in the plane of the leaves.

![Setup and method](docs/setup.jpg)

## Method

1. **Segmentation.** We select the plant with one click per clip ([annotate.py](src/annotate.py)), and SAM 3 tracks it through every frame ([generate_tracking_mask.py](src/generate_tracking_mask.py)).
2. **Optical flow.** We compute DIS optical flow between consecutive frames.
3. **Camera-motion removal.** We fit the background's shift, rotation and zoom with RANSAC and subtract it from the plant's flow, so only the plant's own movement remains.
4. **Per-clip metrics** ([metrics.py](src/helpers/metrics.py), [generate_metrics.py](src/generate_metrics.py)):
   - **Motion (1/s), the primary outcome:** mean plant flow divided by plant size, both in pixels. Camera distance and focal length cancel out, so this metric needs no scale.
   - **Shape change, a supporting outcome:** 1 − IoU of the plant outline 0.1 s apart. It rises with both sway and deformation.
   - **Speed (mm/s), descriptive only:** motion (1/s) × the plant's size in mm. On the drone, we measure the plant's size in its fan-off reference clip, where the drone was mounted at a known height, using the calibrated focal length; the hover height varied too much to set the scale. On the phone, the ArUco marker sets the scale.
   - We leave out drone frames from 1 s before a landing (telemetry height below half the hover height). This affects one clip.
5. **Statistics** ([generate_summary.py](src/generate_summary.py)):
   - The plant is the unit of analysis. We divide each plant's value by its own reference value, from the same camera with the same fan setting.
   - We report the median ratio across plants, its range, and a two-sided sign test. With 8 plants, 8 of 8 moving more gives p = 0.008.
   - Motion is the primary outcome. With Holm correction over its five drone-camera comparisons against a reference (all rows of Table 1 except the last), each adjusted p is 0.039.
   - The phone camera is a cross-check, not a main result. We analyse it the same way as the drone camera but never pool the two. Only 5 of the 8 plants have a phone reference clip (calendula, avocado and asparagus have none), and only 4 of those also have a phone clip at 50 cm. Its smallest possible p is therefore 0.06, against 0.008 with all 8 plants, so we only check that the direction of each effect agrees.

## Results

**Table 1.** Median ratio across plants, with the range across plants in brackets. n/N is the number of plants whose value increased; p is from a two-sided sign test.

| Comparison | Drone camera, motion | Drone camera, shape change | Phone camera, motion |
|---|---|---|---|
| Hover 30 cm vs reference, fan off | 41× (4.2–96×; 8/8, p = 0.008) | 11× (2.5–27×; 8/8, p = 0.008) | 9.1× (4.1–21×; 5/5) |
| Hover 50 cm vs reference, fan off | 43× (5.6–97×; 8/8, p = 0.008) | 11× (2.6–34×; 8/8, p = 0.008) | 14× (6.1–20×; 4/4) |
| Fan on vs off, drone not flying | 29× (2.4–70×; 8/8, p = 0.008) | 4.8× (1.2–22×; 8/8, p = 0.008) | 7.2× (2.6–21×; 5/5) |
| Hover 30 cm vs reference, fan on | 2.5× (1.1–9.7×; 8/8, p = 0.008) | 2.1× (1.2–3.4×; 8/8, p = 0.008) | 2.0× (1.2–2.6×; 5/5) |
| Hover 50 cm vs reference, fan on | 2.2× (1.1–3.1×; 7/7, p = 0.016) | 2.1× (1.0–3.2×; 7/7, p = 0.016) | 2.3× (1.1–3.0×; 4/4) |
| Hover 30 cm vs 50 cm, fan off | 1.00× (0.55–1.5×; 4/8, p = 1.0) | 1.00× (0.52–1.5×; 4/8, p = 1.0) | 0.84× (0.67–1.6×; 2/7) |

- **Hovering set otherwise still plants in motion.** Without the drone, leaf motion stayed at the measurement's noise level (0.8 mm/s on the drone camera, median of plants). With the drone hovering, it rose to 24 mm/s at 30 cm and 35 mm/s at 50 cm, and every plant moved more (8 of 8, p = 0.008). Because the reference sits at the noise level, the size of these ratios (41–43×) and their wide range mainly reflect that noise level. We therefore read them as "still versus moving" rather than as a precise factor.
- **The drone added motion even in side wind.** The fan alone raised leaf motion to 21 mm/s. Hovering in the same wind roughly doubled it (2.5× at 30 cm, 8 of 8 plants; 2.2× at 50 cm, 7 of 7), to 42 mm/s. Both conditions involve real motion here, so these ratios are the most informative.
- **Shape change followed motion.** The plant outline changed about 11× more over 0.1 s while the drone hovered (8 of 8 plants), and about 2× more when it hovered in side wind.
- **Hover height made no consistent difference.** Leaf motion was the same at 30 and 50 cm in median (1.00×; 4 of 8 plants moved more at 30 cm). For some plants the actual height difference was smaller than planned (see Interpretation).
- **The phone camera agreed in direction.** Every plant with a phone reference moved more while the drone hovered (median 9.1–14×), and both cameras gave side-wind ratios of about 2×. The phone's shape change also rose: 2.8× at 30 cm (5 of 5 plants) and 4.9× at 50 cm (4 of 4) with the fan off, and 1.6× (5 of 5) and 1.5× (3 of 4) with the fan on. The one exception was lemon balm at 50 cm with the fan on (0.96×).
- **Soft-leaved plants moved the most.** While hovering, lemon balm (74–86 mm/s) and perilla (60–88 mm/s) moved the most; burdock, palledium and asparagus moved the least (16–29 mm/s).

![Results across all plants](docs/summary.jpg)

## Interpretation

We did not measure the airflow, so the following are hypotheses.

- **Downwash strength.** Momentum theory, v = √(T / 2ρA) with T = 0.78 N and A ≈ 0.018 m², gives about 4 m/s at the rotors, comparable to a desk fan.
- **Unsteady jet.** Four rotors, blade-pass pulsing and position-hold drift make the jet sweep across the canopy, so the leaves flutter rather than bend once.
- **Smaller effect in wind.** Leaves already streamlined by the fan catch less additional force (Vogel, 1989), and the side wind deflects the downwash.
- **No consistent height effect.** 30 cm and 50 cm are only about 4 and 7 rotor diameters below the drone, and the merged rotor jets slow down only gradually over this range. In addition, the actual heights differed less than planned for some plants: at a true 30 and 50 cm, a plant should look about 1.7× larger at 30 cm, but perilla, asparagus, burdock and palledium look about the same size at both.
- **Smaller phone ratios (7–14×, against 29–43× on the drone).** Without wind, both references sit at the measurement's noise level, and that level differs between the cameras (frame rate, resolution, compression). The phone's side view also captures mostly vertical motion. Both cameras agree on the side-wind ratios of about 2×, where neither reference is at the noise level.

## Implications for NDVI

NDVI = (NIR − Red) / (NIR + Red) assumes the canopy is static during and between captures. We expect the following consequences, although we did not measure them.

- **Band misregistration.** At 30 mm/s, a leaf moves 1.5 mm in the 50 ms between sequential band captures. With the Tello's camera at 30 cm, that is about 5 px, enough to produce false NDVI values at leaf edges.
- **Motion blur** mixes leaf and soil pixels.
- **Leaf angle and canopy gaps** change reflectance and expose soil.
- **Variation between visits** may hide slow changes such as stress or growth.

Mitigations worth testing:
- hovering higher and zooming in
- snapshot multispectral cameras with short exposures
- imaging while flying past
- selecting still frames with this pipeline

## Limitations

- **One run per condition** (we planned 3). The statistics therefore compare across plants, not within a plant.
- **Hover only,** at two heights; we did not test forward flight.
- **2D motion only:** optical flow captures motion in the image plane.
- **Residual camera motion:** after compensation, plant motion in the median hover clip is 5× (drone) and 8× (phone) the leftover background motion. The plant is also closer to the drone camera than the background, so drone drift that the background fit removes still shifts the plant slightly (parallax), which can add to hover motion on the drone camera. The tripod-mounted phone has no camera motion and shows the same direction of effect for every plant.
- **Incomplete phone data:** 8 of the 48 runs have no phone clip, which leaves three plants without a phone reference. In 6 phone clips the ArUco marker was not detected, so they have no mm/s value. Motion (1/s) and the ratios need no scale and are unaffected.
- **Hover height:** the drone's actual height above the plant varied from the nominal 30 and 50 cm. The motion metric and every ratio are unaffected, because they are relative to the plant's size in the image, and the mm/s figures use the plant's size from the reference clip for the same reason. The 30 vs 50 cm comparison, however, is weak.

## Payload flight tests

We flew the Tello with 20–60 g of payload to see whether it can carry a small sensor. The table covers flights longer than 1 min ([logs](drone_control/FlightTestHarness/logs/)).

| Payload | Flights | Battery use | Max. internal temperature |
|---|---|---|---|
| 20 g | 4 | 18–24 %/min | 72–90 °C |
| 40 g | 1 | 29 %/min | 78 °C |
| 60 g | 1 | 30 %/min | 86 °C |

- At 40–60 g, battery drain was about 1.5× that at 20 g.
- The 60 g flight lasted 2.7 min before the drone landed automatically at 19 %.
- We did not record a full-length flight without payload for comparison.

## Reproduction

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/). Run from `src/`:

```bash
uv run python ../camera_calibration/calibrate.py  # Tello focal length (result already saved)
uv run python annotate.py               # select the plant, one click per clip
uv run python generate_tracking_mask.py # SAM 3 tracking
uv run python generate_metrics.py       # per-frame and per-clip metrics
uv run python generate_summary.py       # statistics
```

- **GPU dependencies:** `annotate.py` and `generate_tracking_mask.py` require `torch` and `transformers`. They are commented out in `pyproject.toml`; enable them on a GPU machine.
- **Raw data (2 GB)** is not in the repository. Download [downwash-clean-data.rar](https://drive.google.com/file/d/1UcObBrlZ-P-hkVl7ZSvS-638gnCgggF2/view?usp=sharing) from Google Drive and extract it in the repository root. This creates `data/p<N>_<plant>/<ReferenceRun|HoverRun>/h<height>_r<run>/`, where `r2` is the fan-on run.
- **Other scripts:** recording and flight-test scripts are in `drone_control/`, and literature for each step is in [references.md](references.md).

## Team

- **Kabir Tamari:** data analysis, segmentation, video
- **Binay Kumar:** experiment setup, drone code

## Acknowledgements

We thank [Martin Cooney](https://www.hh.se/english/information-english/search-staff.html?person=32A50F1D-0935-4B8D-A57D-331126F8A27D) (Halmstad University) for providing the plants and space for data collection and for guiding the project.

**AI disclosure:** AI tools assisted with the framing and visual design of the video's slides and figures. All analysis and results were tested and checked by the team.
