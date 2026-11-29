"""Shared helpers: queries, prompt encoding, detection parsing."""
import json
import re
from pathlib import Path

import config as C

try:   # networks that intercept TLS: make Python trust the Windows certificate store
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass


def setup_logging(logfile, mode="a"):
    import logging
    C.LOGS_DIR.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True,
                        handlers=[logging.FileHandler(C.LOGS_DIR / logfile, mode=mode, encoding="utf-8"),
                                  logging.StreamHandler()])
    for n in ("httpx", "httpcore", "huggingface_hub", "urllib3"):
        logging.getLogger(n).setLevel(logging.WARNING)


def load_manifest():
    if not C.MANIFEST.exists():
        raise SystemExit("data/manifest.json not found -> run prepare_data.py (step 1) first.")
    return load_json(C.MANIFEST)


def load_json(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, p):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)


def to_norm(b):
    s = C.COORD_SCALE
    return [b[0] / C.IMG_W * s, b[1] / C.IMG_H * s, b[2] / C.IMG_W * s, b[3] / C.IMG_H * s]


def to_pixels(b):
    s = C.COORD_SCALE
    return [b[0] / s * C.IMG_W, b[1] / s * C.IMG_H, b[2] / s * C.IMG_W, b[3] / s * C.IMG_H]


def proposals_text(rec):
    if not rec["proposals"]:
        return "No tracked vehicle proposals."
    lines = [f"id{p['track_id']} {p['label']} {[int(v) for v in to_norm(p['bbox'])]}" for p in rec["proposals"]]
    return ("Tracked vehicle proposals (YOLOv11 + ByteTrack, boxes [x1,y1,x2,y2] on a 0-1000 grid):\n"
            + "\n".join(lines))


def build_queries(rec):
    """Deterministic set of queries per sample. Teacher and student MUST see identical text."""
    ctx = proposals_text(rec)
    props = sorted(rec["proposals"], key=lambda p: -(p["bbox"][2] - p["bbox"][0]) * (p["bbox"][3] - p["bbox"][1]))

    def name(p):
        return f"{p['label']} id{p['track_id']}"
    if len(props) >= 2:   # largest vehicle vs. a bus/truck if present, else the second largest
        ref = next((p for p in props[1:] if p["label"] in ("bus", "truck")), props[1])
        spatial = f"Describe the position of the {name(props[0])} relative to the {name(ref)}."
    elif props:
        spatial = f"Describe the position of the {name(props[0])} relative to the ego vehicle."
    else:
        spatial = "Describe the position of the nearest vehicle relative to the ego vehicle."
    return {
        "describe": f"{ctx}\nDescribe this driving scene: the road, the traffic and what the ego vehicle should watch out for.",
        "detect": (f"{ctx}\nOutput the final vehicle detections as a JSON list of "
                   '{"label": str, "bbox_2d": [x1, y1, x2, y2]} with coordinates normalised to a 0-1000 grid (x/width*1000, y/height*1000). '
                   f"Allowed labels: {', '.join(C.VEHICLES)}."),
        "spatial": f"{ctx}\n{spatial}",
    }


def chat_prompt(processor, text):
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def encode(processor, image, text, answer=None):
    """Returns (inputs, prompt_len). If answer is given, the sequence is prompt+answer+<|im_end|>
    and the answer span is [prompt_len, seq_len)."""
    prompt = chat_prompt(processor, text)
    p = processor(text=[prompt], images=[image], return_tensors="pt")
    plen = p["input_ids"].shape[1]
    if answer is None:
        return p, plen
    full = processor(text=[prompt + answer + "<|im_end|>"], images=[image], return_tensors="pt")
    return full, plen


def parse_detections(text):
    """Parse a VLM answer into [{'label','bbox','score'}]. Robust to code fences / truncation."""
    objs = []
    m = re.search(r"\[.*\]", text, re.S)
    if m:
        try:
            objs = json.loads(m.group(0))
        except Exception:
            objs = []
    if not objs:
        for o in re.findall(r"\{[^{}]*\}", text):
            try:
                objs.append(json.loads(o))
            except Exception:
                pass
    out = []
    for d in objs if isinstance(objs, list) else []:
        if not isinstance(d, dict):
            continue
        box = d.get("bbox_2d", d.get("bbox"))
        lab = str(d.get("label", "")).lower()
        if lab in C.VEHICLES and isinstance(box, list) and len(box) == 4:
            try:
                out.append({"label": lab, "bbox": to_pixels([float(v) for v in box]), "score": float(d.get("score", 1.0))})
            except (TypeError, ValueError):
                pass
    return out
