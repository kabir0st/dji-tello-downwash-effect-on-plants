import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
ANNOT_DIR = ROOT / "annotations"
OUT_DIR = ROOT / "outputs"
MASK_DIR = OUT_DIR / "masks"
RUNS_DIR = OUT_DIR / "runs"
METRICS_DIR = OUT_DIR / "gen_metrics"

# Tello 960x720 intrinsics from the ChArUco calibration (camera_calibration/calibrate.py)
TELLO_CALIB = ROOT / "camera_calibration" / "tello_front_960x720.json"
_K = json.loads(TELLO_CALIB.read_text())["camera_matrix"]["data"]
TELLO_FOCAL_PX = (_K[0] + _K[4]) / 2  # mean of fx and fy, about 930.7 px

# SAM_MODEL = "facebook/sam2.1-hiera-large"
SAM_MODEL = "facebook/sam3"

# HSV plant masking, OpenCV HSV (H 0-180, S/V 0-255)
PLANT_HSV_LO = (20, 50, 40)
PLANT_HSV_HI = (90, 255, 255)
TARP_HSV_LO = (90, 40, 40)
TARP_HSV_HI = (130, 255, 255)
MIN_BLOB_PX = 400
