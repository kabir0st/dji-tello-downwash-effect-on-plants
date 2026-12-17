"""Plant motion and shape metrics from SAM masks (method: README, "From video to leaf motion")."""

from collections import deque

import cv2
import numpy as np
import pandas as pd

from helpers.aruco import TAG_SIZE_MM, detect_tags, make_detector, tag_width_px
from helpers.configs import TELLO_FOCAL_PX
from helpers.masks import iter_masks

LAG_S = 0.1  # shape change is measured between masks 0.1 s apart, whatever the fps

# every 8th background pixel is used to fit the camera motion
BG_STEP = 8
TAG_FRAMES = 30  # frames searched for the ArUco tag
COLUMNS = ["frame", "t_s", "area", "iou_lag", "flow_mean_px", "bg_residual_px"]


def iou(a, b):
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else np.nan


def camera_motion(flow, bg, xy):
    # shift + rotation + zoom of the background between two frames, as a 2x3 matrix
    sel = bg[::BG_STEP, ::BG_STEP]
    src = xy[::BG_STEP, ::BG_STEP][sel]
    dst = src + flow[::BG_STEP, ::BG_STEP][sel]
    M = None
    if len(src) >= 3:
        # background points more than 1 px from the fit are ignored (tarp flutter)
        M, _ = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=1.0
        )
    return np.float64([[1, 0, 0], [0, 1, 0]]) if M is None else M


def flow_metrics(flow, xy, plant, bg, M):
    # the flow the camera motion alone would cause
    cam = xy @ M[:, :2].T + M[:, 2] - xy
    net = np.linalg.norm(flow - cam, axis=2)
    row = {}
    if bg.any():
        row["bg_residual_px"] = float(np.median(net[bg]))
    if plant.any():
        row["flow_mean_px"] = float(net[plant].mean())
    return row


def frame_metrics(video_path, mask_file, fps):
    lag = max(1, round(LAG_S * fps))
    history = deque(maxlen=lag)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    # px gap between the plant edge and the background sample
    kernel = np.ones((9, 9), np.uint8)
    cap = cv2.VideoCapture(video_path)
    rows, prev = [], None
    # current frame -> frame 0
    to_first = np.eye(3)
    try:
        for i, m in iter_masks(mask_file):
            ok, frame = cap.read()
            if not ok:
                break
            h, w = m.shape
            # dis optical flow only accepts single channel 8 bit images
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            row = {"frame": i, "t_s": i / fps}
            if prev is None:
                ys, xs = np.mgrid[: gray.shape[0], : gray.shape[1]]
                # full-size pixel coordinates
                xy = np.dstack([xs, ys]).astype(np.float32)
            else:
                prev_gray, prev_plant = prev
                flow = dis.calc(prev_gray, gray, None)
                # choosing pixels except the plant
                bg = cv2.erode((~prev_plant).astype(np.uint8), kernel) > 0
                # estimating camera motion from the background
                M = camera_motion(flow, bg, xy)
                row |= flow_metrics(flow, xy, prev_plant, bg, M)
                to_first = to_first @ np.linalg.inv(np.vstack([M, [0, 0, 1]]))
            # undo the camera motion so shape is measured as if the camera never moved
            stable = cv2.warpAffine(m.astype(np.uint8), to_first[:2], (w, h), flags=cv2.INTER_NEAREST) > 0
            row["area"] = int(stable.sum())
            if len(history) == lag:
                row["iou_lag"] = iou(stable, history[0])
            history.append(stable)
            prev = (gray, m)
            rows.append(row)
    finally:
        cap.release()
    return pd.DataFrame(rows, columns=COLUMNS)


def tag_mm_per_px(video_path):
    detector = make_detector()
    cap = cv2.VideoCapture(video_path)
    widths = []
    for _ in range(TAG_FRAMES):
        ok, frame = cap.read()
        if not ok:
            break
        widths += [tag_width_px(c) for _, c in detect_tags(frame, detector)]
    cap.release()
    return TAG_SIZE_MM / float(np.median(widths)) if widths else np.nan


def mm_per_px(run, cam):
    # phone: the ArUco tag. drone: the run's height and the calibrated focal length, used only on the
    # reference runs (drone mounted at a measured height) to size the plant; see generate_metrics.py
    if cam == "phone":
        return tag_mm_per_px(run[cam])
    return run["height_cm"] * 10 / TELLO_FOCAL_PX


def summarize(df, fps, mm):
    size_px = np.sqrt(df["area"].median())
    flow = df["flow_mean_px"].mean()
    residual = df["bg_residual_px"].mean()
    return {
        "n_frames": len(df),
        "empty_frames": int((df["area"] == 0).sum()),
        "size_px": size_px,
        # mean plant motion in mm/s (phone: ArUco tag; drone: replaced in generate_metrics.py)
        "flow_mm_s": flow * fps * mm,
        # the same in plant-sizes per second: px / px, so it needs no mm scale
        "flow_rel_s": flow * fps / size_px,
        # plant motion / leftover background motion after removing the camera motion
        "signal_ratio": flow / residual if residual else np.nan,
        "shape_change": (1 - df["iou_lag"]).mean(),
    }
