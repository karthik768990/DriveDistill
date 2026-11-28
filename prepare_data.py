"""Step 1: build the fixed 70/30 split, run YOLOv11 + ByteTrack, save frames + proposals + GT.

usage:
  python prepare_data.py --videos_dir <BDD100K videos dir> --labels_dir <BDD100K MOT label json dir>

Videos are sorted by filename and numbered 1..100. Video i<=70 -> train, 71..100 -> test (NO random split).
"""
import argparse
import logging
from pathlib import Path

import cv2
from ultralytics import YOLO

import config as C
from common import save_json


def load_gt(labels_dir, stem):
    """BDD100K MOT labels: <stem>.json = list of frames {frameIndex, labels:[{category, box2d}]}.
    Returns {list_index: [{'label','bbox'}]} in ORIGINAL 1280x720 pixels."""
    p = Path(labels_dir) / f"{stem}.json"
    if not p.exists():
        logging.warning("no labels for %s", stem)
        return {}
    import json
    frames = json.load(open(p, encoding="utf-8"))
    gt = {}
    for i, fr in enumerate(frames):
        boxes = []
        for l in fr.get("labels", []):
            cat = {"motor": "motorcycle", "bike": "bicycle"}.get(l["category"], l["category"])
            if cat in C.VEHICLES and "box2d" in l:
                b = l["box2d"]
                boxes.append({"label": cat, "bbox": [b["x1"], b["y1"], b["x2"], b["y2"]]})
        gt[i] = boxes
    return gt


def scale(box, sx, sy):
    return [box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos_dir", required=True)
    ap.add_argument("--labels_dir", required=True)
    args = ap.parse_args()

    C.LOGS_DIR.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(C.LOGS_DIR / "prepare_data.log"), logging.StreamHandler()])

    videos = sorted(Path(args.videos_dir).glob("*.mp4"))
    if len(videos) < C.NUM_VIDEOS:
        raise SystemExit(f"need {C.NUM_VIDEOS} videos, found {len(videos)}")
    videos = videos[:C.NUM_VIDEOS]
    logging.info("video index -> file (verify this mapping!):")
    for i, v in enumerate(videos, 1):
        logging.info("  %3d -> %s", i, v.name)

    yolo = YOLO(C.YOLO_WEIGHTS)
    C.FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    keep = set(C.SAMPLE_LABEL_IDX)

    for vidx, vpath in enumerate(videos, 1):
        split = "train" if C.TRAIN_RANGE[0] <= vidx <= C.TRAIN_RANGE[1] else "test"
        gt = load_gt(args.labels_dir, vpath.stem)
        stream = yolo.track(source=str(vpath), tracker=C.TRACKER, stream=True, persist=True,
                            vid_stride=C.VIDEO_STRIDE_FRAMES, classes=list(C.COCO_TO_VEHICLE), verbose=False)
        for li, r in enumerate(stream):          # li = label-frame index (5 fps)
            if li not in keep:
                continue
            h, w = r.orig_img.shape[:2]
            sx, sy = C.IMG_W / w, C.IMG_H / h
            img = cv2.resize(r.orig_img, (C.IMG_W, C.IMG_H))
            sid = f"{vidx:03d}_{C.SAMPLE_LABEL_IDX.index(li)}"
            fpath = C.FRAMES_DIR / f"{sid}.jpg"
            cv2.imwrite(str(fpath), img)
            props = []
            if r.boxes is not None and len(r.boxes):
                ids = r.boxes.id.int().tolist() if r.boxes.id is not None else [-1] * len(r.boxes)
                for tid, cls, box, conf in zip(ids, r.boxes.cls.int().tolist(),
                                               r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
                    props.append({"track_id": tid, "label": C.COCO_TO_VEHICLE[cls],
                                  "bbox": scale(box, sx, sy), "score": conf})
            manifest.append({
                "id": sid, "split": split, "video_idx": vidx, "video": vpath.name, "label_idx": li,
                "frame_path": str(fpath.relative_to(C.ROOT)).replace("\\", "/"),
                "proposals": props,
                "gt": [{"label": g["label"], "bbox": scale(g["bbox"], sx, sy)} for g in gt.get(li, [])],
            })
        logging.info("video %d/%d (%s) done, split=%s", vidx, len(videos), vpath.name, split)

    save_json(manifest, C.MANIFEST)
    n_tr = sum(m["split"] == "train" for m in manifest)
    logging.info("manifest: %d samples (train=%d, test=%d)", len(manifest), n_tr, len(manifest) - n_tr)


if __name__ == "__main__":
    main()
