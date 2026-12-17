import time

import pandas as pd

from helpers.clip import clip_fps, first_frame, frame_count
from helpers.configs import METRICS_DIR
from helpers.masks import check_masks, mask_path
from helpers.metrics import frame_metrics, mm_per_px, summarize
from helpers.utils import iter_clips

FRAMES_DIR = METRICS_DIR / "frames"


def condition(run):
    if run["run_info"]["run_type"] == "HoverRun":
        return f"hover_{run['height_cm']}"
    return "ref"


def load_frames(run, cam, masks, fps):
    path = FRAMES_DIR / f"{run['clip_id']}_{cam}.json"
    if path.exists() and path.stat().st_mtime > masks.stat().st_mtime:
        return pd.read_json(path, orient="records")
    t0 = time.time()
    df = frame_metrics(run[cam], masks, fps)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_json(path, orient="records")
    print(f"{path.name}: {len(df)} frames in {time.time() - t0:.0f} s")
    return df


def drop_landing(run, cam, df):
    """Drone camera, hover runs: drop frames from 1 s before the drone falls below half its hover height."""
    if cam != "video" or run["run_info"]["run_type"] != "HoverRun":
        return df
    h = run["telemetry"][["t_s", "h"]]
    low = h.loc[h["h"] < h["h"].median() / 2, "t_s"]
    return df if low.empty else df[df["t_s"] < low.iloc[0] - 1.0]


def drone_mm_from_plant_size(df):
    """Drone camera: mm/s = motion relative to plant size (1/s) x the plant's size in mm.

    The hover height often differed from the nominal 30/50 cm, so it can't set the mm scale.
    Each plant's size is measured instead in its fan-off reference clip(s), where the drone
    was mounted at a measured height. Within a plant, mm/s then compares like flow_rel_s.
    """
    drone = df["cam"] == "video"
    ref = drone & (df["condition"] == "ref") & ~df["side_wind"]
    size_mm = (df.loc[ref, "size_px"] * df.loc[ref, "mm_per_px"]).groupby(df.loc[ref, "plant"]).mean()
    plant_mm = df.loc[drone, "plant"].map(size_mm)
    df.loc[drone, "plant_size_mm"] = plant_mm
    df.loc[drone, "mm_per_px"] = plant_mm / df.loc[drone, "size_px"]
    df.loc[drone, "flow_mm_s"] = df.loc[drone, "flow_rel_s"] * plant_mm
    return df


def main():
    rows = []
    for plant, run, cam in iter_clips():
        clip, clip_id = run[cam], run["clip_id"]
        masks = mask_path(clip_id, cam)
        shape = first_frame(clip).shape[:2]
        ok, reason, _ = check_masks(masks, shape, frame_count(clip))
        if not ok:
            print(f"skipped {clip_id} {cam}: masks {reason}")
            continue
        fps = clip_fps(run, cam)
        df = drop_landing(run, cam, load_frames(run, cam, masks, fps))
        mm = mm_per_px(run, cam)
        rows.append(
            {
                "plant_id": plant["plant_id"],
                "plant": plant["plant_name"],
                "clip_id": clip_id,
                "cam": cam,
                "condition": condition(run),
                "side_wind": run["side_wind"],
                "height_cm": run["height_cm"],
                "repeat": run["repeat"],
                "fps": fps,
                "mm_per_px": mm,
                "drone_h_cm": float(run["telemetry"]["h"].median()),
                **summarize(df, fps, mm),
            }
        )
    out = METRICS_DIR / "clips.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    drone_mm_from_plant_size(pd.DataFrame(rows)).to_json(out, orient="records", indent=1)
    print(f"saved {len(rows)} clips to {out}")


if __name__ == "__main__":
    main()
