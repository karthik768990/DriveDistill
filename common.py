"""Shared helpers: queries, prompt encoding, detection parsing."""
import json
import re
from pathlib import Path

import config as C


def load_json(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, p):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)


def proposals_text(rec):
    if not rec["proposals"]:
        return "No tracked vehicle proposals."
    lines = [f"id{p['track_id']} {p['label']} [{', '.join(str(int(v)) for v in p['bbox'])}]"
             for p in rec["proposals"]]
    return "Tracked vehicle proposals (YOLOv11 + ByteTrack, pixel xyxy):\n" + "\n".join(lines)


def build_queries(rec):
    """Deterministic set of queries per sample. Teacher and student MUST see identical text."""
    ctx = proposals_text(rec)
    labels = [p["label"] for p in rec["proposals"]]
    a = next((l for l in labels if l == "car"), labels[0] if labels else "car")
    b = next((l for l in labels if l in ("bus", "truck")), "bus")
    return {
        "describe": f"{ctx}\nDescribe this driving scene: the road, the traffic and what the ego vehicle should watch out for.",
        "detect": (f"{ctx}\nOutput the final vehicle detections as a JSON list of "
                   '{"label": str, "bbox_2d": [x1, y1, x2, y2]} in pixel coordinates of this image. '
                   f"Allowed labels: {', '.join(C.VEHICLES)}."),
        "spatial": f"{ctx}\nDescribe the position of the {a} relative to the {b}.",
    }


def encode(processor, image, text, answer=None):
    """Returns (inputs, prompt_len). If answer is given, the sequence is prompt+answer+<|im_end|>
    and the answer span is [prompt_len, seq_len)."""
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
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
                out.append({"label": lab, "bbox": [float(v) for v in box], "score": float(d.get("score", 1.0))})
            except (TypeError, ValueError):
                pass
    return out
