# Downwash Effects of a DJI Tello on Potted Plants

Nano drones are well suited to close-range multispectral imaging (NDVI, NIR) of individual plants, but at that range the plant sits inside the rotor downwash. We hovered an 80 g DJI Tello 30 cm and 50 cm above 8 potted plants and quantified leaf motion with optical flow.

▶ **Video:** https://youtu.be/NWQLOaltLjE

![Perilla under a hovering Tello](docs/preview.gif)

## Key findings

- **Hovering increases leaf motion 41–49×** compared with the same plant with the drone not flying (8 of 8 plants, p = 0.008). A desk fan alone gives 29×.
- **Leaves deform, not just sway:** the change in plant outline over 0.1 s increases about 10× (8 of 8 plants).
- **In existing wind, the drone still roughly doubles leaf motion** (2.2–2.5×, every plant).
- **50 cm is no gentler than 30 cm:** there is no measurable difference between the two heights.

A hovering nano drone therefore images a canopy that is moving and changing shape.

## Experimental setup

| | Fan off | Fan on |
|---|---|---|
| Reference (drone mounted above the plant, motors off) | ✓ | ✓ |
| Hover 30 cm | ✓ | ✓ |
| Hover 50 cm | ✓ | ✓ |

- **Plants:** perilla, burdock, lemon balm, calendula, wild strawberry, avocado, palledium, asparagus.
- **Wind:** a desk fan blowing from the side.
- **Cameras:** each run was filmed by two cameras at once, giving 88 clips of 10–20 s (48 from the drone, 40 from the phone).
  - The Tello's downward camera, at about 30 fps, with telemetry at 10 Hz.
  - A Pixel 7a on a tripod, filming from the side at 60 fps, with a 50 mm ArUco marker in the plane of the leaves.

![Setup and method](docs/setup.jpg)

## Method

1. **Segmentation.** The plant is selected with one click per clip ([annotate.py](src/annotate.py)) and tracked through every frame with SAM 3 ([generate_tracking_mask.py](src/generate_tracking_mask.py)).
2. **Optical flow.** DIS optical flow is computed between consecutive frames.
3. **Camera-motion removal.** The background's shift, rotation and zoom are fitted with RANSAC and subtracted from the plant's flow.
4. **Per-clip metrics** ([metrics.py](src/helpers/metrics.py)):
   - **Motion (1/s):** mean plant flow divided by plant size, both in pixels. Camera distance and focal length cancel out, so no calibration is needed.
   - **Shape change:** 1 − IoU of the plant outline 0.1 s apart.
   - **Speed (mm/s):** descriptive only. The scale comes from the ArUco marker on the phone, and from the hover height with an assumed 840 px focal length on the drone.
5. **Statistics** ([generate_summary.py](src/generate_summary.py)):
   - Each plant's value is divided by its own reference value, from the same camera with the same fan setting.
   - We report the median ratio across plants and a two-sided sign test. With 8 plants, 8 of 8 moving more gives p = 0.008.
   - The phone camera has only 4–5 plants with a reference, so its smallest possible p is 0.06. It serves as a check that the direction agrees.

## Results

Median ratio across plants. n/N is the number of plants that increased; p is from the sign test.

| Comparison | Drone camera, motion | Drone camera, shape change | Phone camera, motion |
|---|---|---|---|
| Hover 30 cm vs reference, fan off | 41× (8/8, p = 0.008) | 10.7× (8/8, p = 0.008) | 9× (5/5) |
| Hover 50 cm vs reference, fan off | 49× (8/8, p = 0.008) | 10.6× (8/8, p = 0.008) | 14× (4/4) |
| Fan on vs off, drone not flying | 29× (8/8, p = 0.008) | 4.8× (8/8, p = 0.008) | 7× (5/5) |
| Hover 30 cm vs reference, fan on | 2.5× (8/8, p = 0.008) | 2.1× (8/8, p = 0.008) | 2.0× (5/5) |
| Hover 50 cm vs reference, fan on | 2.2× (7/7, p = 0.016) | 2.1× (7/7, p = 0.016) | 2.3× (4/4) |
| Hover 30 cm vs 50 cm, fan off | 0.93× (3/8, p = 0.73) | 1.0× (4/8, p = 1.0) | 0.84× (2/7) |

- **Typical speeds (drone camera, median of plants):**
  - 0.8 mm/s at reference
  - 22–36 mm/s when hovering
  - 23 mm/s with the fan only
  - 40–42 mm/s with the fan and the drone together
- **Differences between plants:** soft-leaved plants moved the most (lemon balm 78–104 mm/s, perilla 51–65 mm/s). Burdock, palledium and asparagus moved the least (13–29 mm/s).

![Results across all plants](docs/summary.jpg)

## Interpretation

Airflow was not measured, so the following are hypotheses.

- **Downwash strength.** Momentum theory, v = √(T / 2ρA) with T = 0.78 N and A ≈ 0.018 m², gives about 4 m/s at the rotors. That is comparable to a desk fan.
- **Unsteady jet.** Four rotors, blade-pass pulsing and position-hold drift make the jet sweep across the canopy, so the leaves flutter instead of bending once.
- **Smaller effect in wind.** Leaves already streamlined by the fan catch less additional force (Vogel, 1989), and the side wind deflects the downwash.
- **No height effect.** 30 cm and 50 cm are only about 4 and 7 rotor diameters below the drone, and the merged rotor jets slow down only gradually over this range.
- **Smaller phone ratios (7–14×, against 29–49× on the drone).** The phone's reference is near its noise floor, and its side view captures mostly vertical motion. Both cameras agree on the fan-on ratios of about 2×.

## Implications for NDVI

NDVI = (NIR − Red) / (NIR + Red) assumes the canopy is static during and between captures. We expect the following consequences; we did not measure them.

- **Band misregistration.** At 30 mm/s, a leaf moves 1.5 mm, about 4 px at 30 cm, within 50 ms between sequential band captures. This produces false NDVI values at leaf edges.
- **Motion blur** mixes leaf and soil pixels.
- **Leaf angle and canopy gaps** change reflectance and expose soil.
- **Variation between visits** may hide slow changes such as stress or growth.

Mitigations to test:
- hovering higher and zooming in
- snapshot multispectral cameras with short exposures
- imaging while flying past
- selecting still frames with this pipeline

## Limitations

- **One run per condition** (3 were planned). The statistics therefore compare across plants, not within a plant.
- **Hover only,** at two heights; forward flight was not tested.
- **2D motion only:** optical flow captures motion in the image plane.
- **Residual camera motion:** after compensation, plant motion in the median hover clip is 5× (drone) and 8× (phone) the leftover background motion. The tripod-mounted phone shows the same direction of effect for every plant.
- **Uncalibrated drone focal length:** the 840 px value was assumed. It affects only the mm/s figures.

## Payload flight tests

The Tello was flown with 20–60 g payload to assess whether it can carry a small sensor. The table covers flights longer than 1 min ([logs](drone_control/FlightTestHarness/logs/)).

| Payload | Flights | Battery use | Max. internal temperature |
|---|---|---|---|
| 20 g | 4 | 18–24 %/min | 72–90 °C |
| 40 g | 1 | 29 %/min | 78 °C |
| 60 g | 1 | 30 %/min | 86 °C |

- At 40–60 g, battery drain was about 1.5× that at 20 g.
- The 60 g flight lasted 2.7 min before automatic landing at 19 %.
- No full-length flight without payload was recorded for comparison.

## Reproduction

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/). Run from `src/`:

```bash
uv run python annotate.py               # select the plant, one click per clip
uv run python generate_tracking_mask.py # SAM 3 tracking
uv run python generate_metrics.py       # per-frame and per-clip metrics
uv run python generate_summary.py       # statistics
```

- **GPU dependencies:** steps 1–2 require `torch` and `transformers`. They are commented out in `pyproject.toml`; enable them on a GPU machine.
- **Raw videos (2 GB)** are not included. Place them in `data/p<N>_<plant>/<ReferenceRun|HoverRun>/h<height>_r<run>/`, where `r2` is the fan-on run.
- **Other scripts:** recording and flight-test scripts are in `drone_control/`, and literature for each step is in [references.md](references.md).

## Team

- **Kabir Tamari:** data analysis, segmentation, video
- **Binay Kumar:** experiment setup, drone code

## Acknowledgements

We thank [Martin Cooney](https://www.hh.se/english/information-english/search-staff.html?person=32A50F1D-0935-4B8D-A57D-331126F8A27D) (Halmstad University) for providing the plants and space for data collection and for guiding the project.
