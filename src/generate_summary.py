import json

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from helpers.configs import METRICS_DIR

# tested: motion in plant-sizes per second (needs no mm scale) and outline change over 0.1 s.
# mm/s is only reported as typical speeds.
METRICS = ["flow_rel_s", "shape_change"]
OFF, ON = False, True
# (name, numerator, denominator), each side a (condition, side wind) cell
COMPARISONS = [
    ("hover 30 cm vs reference, fan off", ("hover_30", OFF), ("ref", OFF)),
    ("hover 50 cm vs reference, fan off", ("hover_50", OFF), ("ref", OFF)),
    ("fan on vs off, drone not flying", ("ref", ON), ("ref", OFF)),
    ("hover 30 cm vs reference, fan on", ("hover_30", ON), ("ref", ON)),
    ("hover 50 cm vs reference, fan on", ("hover_50", ON), ("ref", ON)),
    ("hover 30 cm vs 50 cm, fan off", ("hover_30", OFF), ("hover_50", OFF)),
]


def records(df):
    return json.loads(df.to_json(orient="records"))  # NaN -> null


def show(title, df):
    print(f"\n=== {title} ===")
    print(df.round(3).to_string())


def ratio(mean, name, num, den):
    """Per (cam, plant): numerator cell / denominator cell, for every metric."""
    def cell(cond, wind):
        rows = mean[(mean["condition"] == cond) & (mean["side_wind"] == wind)]
        return rows[["cam", "plant", *METRICS]]

    out = cell(*num).merge(cell(*den), on=["cam", "plant"], suffixes=("", "_base"))
    for m in METRICS:
        out[m] = out[m] / out.pop(m + "_base")
    out.insert(0, "comparison", name)
    return out


def tests(ratios):
    """Sign test: with no effect, each plant is equally likely to go up or down."""
    rows = []
    for (cam, comparison), g in ratios.groupby(["cam", "comparison"], sort=False):
        for m in METRICS:
            r = g[m].dropna()
            up = int((r > 1).sum())
            rows.append(
                {
                    "cam": cam,
                    "comparison": comparison,
                    "metric": m,
                    "plants": len(r),
                    "increased": up,
                    "median_x": float(np.median(r)),
                    "min_x": float(r.min()),
                    "max_x": float(r.max()),
                    "p": binomtest(up, len(r)).pvalue,
                }
            )
    return pd.DataFrame(rows)


def main():
    df = pd.read_json(METRICS_DIR / "clips.json", orient="records")
    name = df["clip_id"] + "_" + df["cam"]
    empty = name[df["empty_frames"] > 0].tolist()
    print(f"clips with empty mask frames (re-annotate): {', '.join(empty) or 'none'}")

    hover = df[df["condition"].str.startswith("hover")]
    signal = hover.groupby("cam")["signal_ratio"].median()
    show("hover clips: plant motion / leftover background motion (median)", signal.to_frame())

    # mean over runs in the same cell (only perilla has two: wind-off references at 30 and 50 cm)
    mean = df.groupby(["cam", "plant", "condition", "side_wind"], as_index=False)[
        [*METRICS, "flow_mm_s"]
    ].mean()
    speeds = mean.groupby(["cam", "side_wind", "condition"])["flow_mm_s"].median()
    show("typical leaf motion, mm/s (median of plants)", speeds.unstack())

    ratios = pd.concat([ratio(mean, *c) for c in COMPARISONS])
    show("per plant: ratio (x, 1.0 = no difference)", ratios.set_index(["cam", "comparison", "plant"]))
    stats = tests(ratios)
    show("across plants (sign test)", stats.set_index(["cam", "comparison", "metric"]))

    out = METRICS_DIR / "summary.json"
    summary = {
        "empty_mask_clips": empty,
        "hover_signal_ratio": signal.to_dict(),
        "typical_mm_s": records(speeds.reset_index()),
        "ratios": records(ratios),
        "tests": records(stats),
    }
    out.write_text(json.dumps(summary, indent=1))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
