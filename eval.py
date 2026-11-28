"""Step 4: fully OFFLINE evaluation on the 150 test samples (videos 71..100).

Prints: (1) loaded params + memory footprint, (2) detection mAP, (3) BLEU/ROUGE-L drop vs Teacher,
        (4) Final Score = (Teacher GB / Student GB) * (0.6*mAP + 0.4*BLEU).

usage:  python eval.py --base_model <local dir of the student base weights> --adapter student_adapter
"""
import os

os.environ["HF_HUB_OFFLINE"] = "1"          # no internet, ever
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse
import logging
import time

import torch
from peft import PeftModel
from PIL import Image
from rouge_score import rouge_scorer
from sacrebleu.metrics import BLEU
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

import config as C
from common import build_queries, encode, load_json, parse_detections, save_json


def count_params(model):
    packed, logical = 0, 0
    for p in model.parameters():
        n = p.numel()
        packed += n
        logical += n * 2 if p.__class__.__name__ == "Params4bit" else n   # 4-bit packs 2 weights / byte
    return packed, logical


def mean_ap(preds_by_sample, gts_by_sample):
    m = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")
    P, T = [], []
    for sid, gt in gts_by_sample.items():
        pr = preds_by_sample.get(sid, [])
        P.append({"boxes": torch.tensor([d["bbox"] for d in pr], dtype=torch.float32).reshape(-1, 4),
                  "scores": torch.tensor([d.get("score", 1.0) for d in pr], dtype=torch.float32),
                  "labels": torch.tensor([C.VEHICLES.index(d["label"]) for d in pr], dtype=torch.int64)})
        T.append({"boxes": torch.tensor([d["bbox"] for d in gt], dtype=torch.float32).reshape(-1, 4),
                  "labels": torch.tensor([C.VEHICLES.index(d["label"]) for d in gt], dtype=torch.int64)})
    r = m(P, T)
    return float(r["map"]), float(r["map_50"])


def text_scores(hyps, refs):
    bleu = BLEU().corpus_score(hyps, [refs]).score / 100.0
    sc = rouge_scorer.RougeScorer(["rougeL"])
    rl = sum(sc.score(r, h)["rougeL"].fmeasure for h, r in zip(hyps, refs)) / max(len(hyps), 1)
    return bleu, rl


@torch.no_grad()
def generate(model, proc, img, text, max_new=C.TEACHER_MAX_NEW_TOKENS):
    inputs, plen = encode(proc, img, text)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    return proc.batch_decode(out[:, plen:], skip_special_tokens=True)[0].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", default=C.STUDENT_ID, help="local path / cached id of student base weights")
    ap.add_argument("--adapter", default=str(C.ADAPTER_DIR))
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N test samples")
    ap.add_argument("--demo_query", default=None, help='e.g. "Describe the position of the yellow taxi relative to the bus"')
    args = ap.parse_args()

    C.LOGS_DIR.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(C.LOGS_DIR / "eval.log", mode="w"), logging.StreamHandler()])
    log = logging.info

    test = [m for m in load_json(C.MANIFEST) if m["split"] == "test"]
    assert all(C.TEST_RANGE[0] <= m["video_idx"] <= C.TEST_RANGE[1] for m in test)
    if args.limit:
        test = test[:args.limit]
    teacher = load_json(C.TEACHER_ANSWERS)

    # ---------- load student ----------
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float16, llm_int8_skip_modules=["lm_head"])
    model = AutoModelForImageTextToText.from_pretrained(args.base_model, quantization_config=bnb,
                                                        torch_dtype=torch.float16, device_map={"": 0},
                                                        local_files_only=True)
    model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True).eval()
    proc = AutoProcessor.from_pretrained(args.base_model, local_files_only=True)

    # ---------- 1. model efficiency ----------
    packed, logical = count_params(model)
    foot = model.get_memory_footprint()
    adapter_mb = sum(os.path.getsize(os.path.join(args.adapter, f)) for f in os.listdir(args.adapter)) / 1e6
    log("=" * 60 + "\n[MODEL EFFICIENCY]")
    log(f"loaded parameter tensors elements (4-bit packed): {packed:,}")
    log(f"logical parameter count (incl. LoRA)            : {logical:,}  ({logical / 1e9:.3f} B)")
    log(f"memory footprint                                : {foot / 1e6:.1f} MB = {foot / 1e9:.3f} GB")
    log(f"LoRA adapter size on disk                       : {adapter_mb:.1f} MB (limit 100 MB)")
    student_gb = foot / 1e9

    # ---------- 2. generation on test set ----------
    preds_det, preds_yolo, gts = {}, {}, {}
    hyp = {"spatial": [], "describe": []}
    ref = {"spatial": [], "describe": []}
    t0 = time.time()
    for n, rec in enumerate(test):
        sid = rec["id"]
        img = Image.open(C.ROOT / rec["frame_path"]).convert("RGB")
        qs = build_queries(rec)
        det_txt = generate(model, proc, img, qs["detect"])
        preds_det[sid] = parse_detections(det_txt)
        preds_yolo[sid] = [{"label": p["label"], "bbox": p["bbox"], "score": p["score"]} for p in rec["proposals"]]
        gts[sid] = rec["gt"]
        for qn in ("spatial", "describe"):
            hyp[qn].append(generate(model, proc, img, qs[qn]))
            ref[qn].append(teacher[sid][qn]["answer"])
        if n % 10 == 0:
            log(f"  [{n + 1}/{len(test)}] {time.time() - t0:.0f}s")

    # ---------- 3. detection accuracy ----------
    teacher_det = {r["id"]: parse_detections(teacher[r["id"]]["detect"]["answer"]) for r in test}
    s_map, s_map50 = mean_ap(preds_det, gts)
    t_map, t_map50 = mean_ap(teacher_det, gts)
    y_map, y_map50 = mean_ap(preds_yolo, gts)
    log("=" * 60 + f"\n[DETECTION mAP] vs {sum(len(v) for v in gts.values())} GT boxes in {len(gts)} test images")
    log(f"Student mAP@[.5:.95]={s_map:.4f}  mAP@.5={s_map50:.4f}")
    log(f"Teacher mAP@[.5:.95]={t_map:.4f}  mAP@.5={t_map50:.4f}")
    log(f"YOLO-only skeleton  ={y_map:.4f}  mAP@.5={y_map50:.4f}   (sanity baseline)")

    # ---------- 4. reasoning accuracy ----------
    log("=" * 60 + "\n[REASONING: Student vs Teacher reference text]")
    res = {}
    for qn in ("spatial", "describe"):
        b, r = text_scores(hyp[qn], ref[qn])
        res[qn] = (b, r)
        log(f"query='{qn}': Student BLEU={b:.4f} ROUGE-L={r:.4f} | Teacher (self-reference)=1.0000 "
            f"| accuracy drop: BLEU {1 - b:.4f}, ROUGE-L {1 - r:.4f}")
    bleu = res["spatial"][0]          # the PDF's example query is a spatial-relation question
    log(f"BLEU used in the score (spatial query): {bleu:.4f}")
    ex = test[0]
    log(f"\nExample [{ex['id']}] Q: {teacher[ex['id']]['spatial']['query'].splitlines()[-1]}")
    log(f"  Teacher: {ref['spatial'][0]}\n  Student: {hyp['spatial'][0]}")
    if args.demo_query:
        img = Image.open(C.ROOT / ex["frame_path"]).convert("RGB")
        log(f"\nDemo query: {args.demo_query}\n  Student: {generate(model, proc, img, args.demo_query)}")

    # ---------- 5. final score ----------
    ratio = C.TEACHER_SIZE_GB / student_gb
    score = ratio * (0.6 * s_map + 0.4 * bleu)
    log("=" * 60 + "\n[FINAL SCORE]")
    log(f"Teacher size {C.TEACHER_SIZE_GB:.1f} GB / Student size {student_gb:.3f} GB = {ratio:.2f}")
    log(f"Final Score = {ratio:.2f} x (0.6 x {s_map:.4f} + 0.4 x {bleu:.4f}) = {score:.4f}")
    save_json({"student_params_logical": logical, "student_params_packed": packed, "footprint_bytes": foot,
               "student_map": s_map, "student_map50": s_map50, "teacher_map": t_map, "yolo_map": y_map,
               "bleu_spatial": res["spatial"][0], "rougeL_spatial": res["spatial"][1],
               "bleu_describe": res["describe"][0], "rougeL_describe": res["describe"][1],
               "teacher_size_gb": C.TEACHER_SIZE_GB, "student_size_gb": student_gb, "final_score": score},
              C.LOGS_DIR / "eval_results.json")


if __name__ == "__main__":
    main()
