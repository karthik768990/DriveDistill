"""Step 2 (OFFLINE, one-off, on a big GPU): run the Teacher VLM, save answers + hidden states + top-k logits.

The teacher is NEVER needed again afterwards (training and eval read the saved files).

usage:
  python extract_teacher.py --model Qwen/Qwen2.5-VL-72B-Instruct            # multi-GPU / big node
  python extract_teacher.py --model Qwen/Qwen2.5-VL-7B-Instruct --load_4bit  # stand-in teacher (see AMBIGUITIES.md)

Outputs:
  teacher_out/answers.json                   {sample_id: {query_name: {query, answer}}}  (train + test)
  teacher_out/feats/<sample_id>_<q>.pt       train split only: hidden [L,T,D] fp16 over the ANSWER tokens,
                                             ids, topk logits
"""
import argparse
import logging

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

import config as C
from common import build_queries, encode, load_json, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=C.TEACHER_ID)
    ap.add_argument("--load_4bit", action="store_true")
    args = ap.parse_args()

    C.LOGS_DIR.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(C.LOGS_DIR / "teacher_extract.log"), logging.StreamHandler()])
    C.TEACHER_FEATS.mkdir(parents=True, exist_ok=True)

    kw = dict(torch_dtype=torch.bfloat16, device_map="auto")
    if args.load_4bit:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForImageTextToText.from_pretrained(args.model, **kw).eval()
    proc = AutoProcessor.from_pretrained(args.model)
    logging.info("teacher=%s params=%.2fB", args.model, sum(p.numel() for p in model.parameters()) / 1e9)

    manifest = load_json(C.MANIFEST)
    answers = load_json(C.TEACHER_ANSWERS) if C.TEACHER_ANSWERS.exists() else {}  # resumable

    for n, rec in enumerate(manifest):
        sid = rec["id"]
        img = Image.open(C.ROOT / rec["frame_path"]).convert("RGB")
        answers.setdefault(sid, {})
        for qn, qt in build_queries(rec).items():
            fpath = C.TEACHER_FEATS / f"{sid}_{qn}.pt"
            if qn in answers[sid] and (rec["split"] == "test" or fpath.exists()):
                continue
            with torch.no_grad():
                inputs, plen = encode(proc, img, qt)
                inputs = inputs.to(model.device)
                gen = model.generate(**inputs, max_new_tokens=C.TEACHER_MAX_NEW_TOKENS, do_sample=False)
                ans = proc.batch_decode(gen[:, plen:], skip_special_tokens=True)[0].strip()
                answers[sid][qn] = {"query": qt, "answer": ans}

                if rec["split"] == "train":
                    full, plen = encode(proc, img, qt, ans)
                    full = full.to(model.device)
                    out = model(**full, output_hidden_states=True, use_cache=False)
                    hs = out.hidden_states
                    nl = len(hs) - 1
                    idx = [round(f * nl) for f in C.LAYER_FRACS]
                    hidden = torch.stack([hs[i][0, plen:].float().cpu() for i in idx]).half()  # [L,T,D]
                    lg = out.logits[0, plen - 1:-1].float()
                    tv, ti = lg.topk(C.TOPK_LOGITS, dim=-1)
                    torch.save({"hidden": hidden, "layer_fracs": C.LAYER_FRACS,
                                "ids": full["input_ids"][0, plen:].cpu(),
                                "topk_vals": tv.cpu().half(), "topk_idx": ti.cpu().int()}, fpath)
        if n % 5 == 0:
            save_json(answers, C.TEACHER_ANSWERS)
            logging.info("[%d/%d] %s done", n + 1, len(manifest), sid)
    save_json(answers, C.TEACHER_ANSWERS)
    logging.info("finished. answers -> %s", C.TEACHER_ANSWERS)


if __name__ == "__main__":
    main()
