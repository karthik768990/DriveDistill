"""Central configuration for the DriveDistill pipeline. Edit values here, not in the scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ---------------- paths ----------------
DATA_DIR = ROOT / "data"
FRAMES_DIR = DATA_DIR / "frames"
MANIFEST = DATA_DIR / "manifest.json"          # one record per sample (500 total)
TEACHER_DIR = ROOT / "teacher_out"              # teacher answers + saved hidden states
TEACHER_ANSWERS = TEACHER_DIR / "answers.json"
TEACHER_FEATS = TEACHER_DIR / "feats"
ADAPTER_DIR = ROOT / "student_adapter"          # exported LoRA adapter (<100 MB)
LOGS_DIR = ROOT / "logs"

# ---------------- dataset split (FIXED by the project PDF: sequential 70/30, no random split) ----
NUM_VIDEOS = 100
TRAIN_RANGE = (1, 70)       # 1.mp4 .. 70.mp4   (inclusive)
TEST_RANGE = (71, 100)      # 71.mp4 .. 100.mp4 (inclusive)
FRAMES_PER_VIDEO = 5        # ASSUMPTION: 100 videos x 5 = 500 imgs; test = 30 x 5 = 150 GTs
LABEL_FPS = 5               # BDD100K MOT labels are at 5 fps
VIDEO_STRIDE_FRAMES = 6     # 30 fps video / 6 = 5 fps -> aligned with label frames
# label-frame indices (0..199) at which we keep a sample, per video
SAMPLE_LABEL_IDX = [20, 60, 100, 140, 180]

# Images are resized to multiples of 28 so Qwen-VL does not resize again (coords stay consistent).
IMG_W, IMG_H = 644, 364

# Vehicle classes used for detection / mAP
VEHICLES = ["car", "bus", "truck", "motorcycle", "bicycle"]
COCO_TO_VEHICLE = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

# ---------------- skeleton ----------------
YOLO_WEIGHTS = "yolo11n.pt"      # YOLOv11 (ultralytics)
TRACKER = "bytetrack.yaml"       # ByteTrack

# ---------------- models ----------------
# Student = the PDF's example model (Qwen2.5-VL "3B"; ~3.75B params incl. vision tower, 3.09B LLM).
# Its tokenizer is close to (but not guaranteed identical with) the Qwen3-VL teacher's; train_distill.py
# resamples teacher hidden states along the token axis whenever the answer token ids differ.
STUDENT_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
# Teacher = Qwen3-VL-32B-Instruct (vision-language; the Ollama 'qwen3:32b' is text-only and cannot be used).
TEACHER_ID = "Qwen/Qwen3-VL-32B-Instruct"
TEACHER_PARAMS = 33.4e9
TEACHER_SIZE_GB = TEACHER_PARAMS * 2 / 1e9  # bf16 weights -> 66.8 GB (used in the score formula)

# Boxes in prompts/answers use a normalised 0-1000 grid (Qwen3-VL's native format); converted to pixels for mAP.
COORD_SCALE = 1000

# ---------------- distillation ----------------
LAYER_FRACS = [0.5, 1.0]   # relative depths at which hidden states are aligned
TOPK_LOGITS = 16
TEACHER_MAX_NEW_TOKENS = 128

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
# attention projections of the language model only (vision tower excluded) -> keeps adapter small
LORA_TARGET_REGEX = r"^(?!.*visual).*\.(q_proj|k_proj|v_proj|o_proj)$"

EPOCHS = 3
LR = 2e-4
GRAD_ACCUM = 8
W_FEAT = 1.0     # weight of the MSE feature-alignment loss (REQUIRED by the project)
W_CE = 0.5       # weight of CE on teacher answer tokens (helps BLEU; set 0 for pure feature KD)
SEED = 42


def compute_dtype():
    """bf16 on Ampere+ (e.g. RTX 4070), fp16 on T4 (Colab)."""
    import torch
    return torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
