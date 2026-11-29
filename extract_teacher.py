"""Step 2 (OFFLINE, one-off, on a big GPU): run the Teacher VLM, save answers + hidden states + top-k logits.

The teacher is NEVER needed again afterwards (training and eval read the saved files).

usage:
  python extract_teacher.py                                   # Qwen3-VL-32B bf16 on a >=80GB GPU box
  python extract_teacher.py --load_4bit                       # 32B in 4-bit (~20GB): 2xT4 / 24GB GPU
  python extract_teacher.py --load_4bit --gpu_gib 11          # this laptop (use with --gpu_gib 10 --bs_gen 32): spills to RAM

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
from common import build_queries, chat_prompt, encode, load_json, load_manifest, save_json, setup_logging


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=C.TEACHER_ID)
    ap.add_argument("--load_4bit", action="store_true")
    ap.add_argument("--gpu_gib", type=float, default=0, help="cap GPU memory (GiB); rest spills to CPU RAM (slow)")
    ap.add_argument("--cpu_gib", type=float, default=100)
    ap.add_argument("--limit", type=int, default=0, help="debug: only process the first N work items")
    ap.add_argument("--bs_gen", type=int, default=16, help="generation batch (cost/step ~independent of it when offloading)")
    ap.add_argument("--bs_feat", type=int, default=2, help="teacher-forcing batch (full-vocab logits are big)")
    args = ap.parse_args()

    setup_logging("teacher_extract.log")
    manifest = load_manifest()
    C.TEACHER_FEATS.mkdir(parents=True, exist_ok=True)

    dt = C.compute_dtype()
    kw = dict(dtype=dt, device_map="auto")
    if args.load_4bit:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=dt)
    if args.gpu_gib:
        kw["max_memory"] = {0: f"{args.gpu_gib}GiB", "cpu": f"{args.cpu_gib}GiB"}
        if args.load_4bit:
            kw["quantization_config"].llm_int8_enable_fp32_cpu_offload = True
    model = AutoModelForImageTextToText.from_pretrained(args.model, **kw).eval()
    proc = AutoProcessor.from_pretrained(args.model)
    logging.info("teacher=%s params=%.2fB", args.model, sum(p.numel() for p in model.parameters()) / 1e9)

    answers = load_json(C.TEACHER_ANSWERS) if C.TEACHER_ANSWERS.exists() else {}  # resumable

    # work list: (record, query_name, query_text); answer/feature caches make this resumable
    items = [(rec, qn, qt) for rec in manifest for qn, qt in build_queries(rec).items()]
    todo = [it for it in items
            if it[1] not in answers.get(it[0]["id"], {})
            or (it[0]["split"] == "train" and not (C.TEACHER_FEATS / f"{it[0]['id']}_{it[1]}.pt").exists())]
    if args.limit:
        todo = todo[:args.limit]
    logging.info("items total=%d, to do=%d (gen batch=%d, feature batch=%d)", len(items), len(todo),
                 args.bs_gen, args.bs_feat)
    tok = proc.tokenizer
    nl = None

    for c0 in range(0, len(todo), args.bs_gen):
        chunk = todo[c0:c0 + args.bs_gen]
        imgs = [Image.open(C.ROOT / r["frame_path"]).convert("RGB") for r, _, _ in chunk]

        # ---- 1. batched greedy generation (left padding) for items without a cached answer
        gen_idx = [k for k, (r, qn, _) in enumerate(chunk) if qn not in answers.get(r["id"], {})]
        if gen_idx:
            tok.padding_side = "left"
            prompts = [chat_prompt(proc, chunk[k][2]) for k in gen_idx]
            batch = proc(text=prompts, images=[imgs[k] for k in gen_idx], padding=True,
                         return_tensors="pt").to(model.device)
            with torch.no_grad():
                gen = model.generate(**batch, max_new_tokens=C.TEACHER_MAX_NEW_TOKENS, do_sample=False)
            texts = proc.batch_decode(gen[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
            for k, t in zip(gen_idx, texts):
                r, qn, qt = chunk[k]
                answers.setdefault(r["id"], {})[qn] = {"query": qt, "answer": t.strip()}
            save_json(answers, C.TEACHER_ANSWERS)

        # ---- 2. teacher-forced pass (right padding): hidden states + top-k logits over the ANSWER tokens
        feat_idx = [k for k, (r, qn, _) in enumerate(chunk)
                    if r["split"] == "train" and not (C.TEACHER_FEATS / f"{r['id']}_{qn}.pt").exists()]
        tok.padding_side = "right"
        for f0 in range(0, len(feat_idx), args.bs_feat):
            ks = feat_idx[f0:f0 + args.bs_feat]
            plens = [encode(proc, imgs[k], chunk[k][2])[1] for k in ks]
            fulls = [chat_prompt(proc, chunk[k][2]) + answers[chunk[k][0]["id"]][chunk[k][1]]["answer"] + "<|im_end|>"
                     for k in ks]
            batch = proc(text=fulls, images=[imgs[k] for k in ks], padding=True, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model(**batch, output_hidden_states=True, use_cache=False)
            hs = out.hidden_states
            nl = len(hs) - 1
            idx = [round(f * nl) for f in C.LAYER_FRACS]
            for b, k in enumerate(ks):
                r, qn, _ = chunk[k]
                end = int(batch["attention_mask"][b].sum())
                hidden = torch.stack([hs[i][b, plens[b]:end].float().cpu() for i in idx]).half()   # [L,T,D]
                tv, ti = out.logits[b, plens[b] - 1:end - 1].float().topk(C.TOPK_LOGITS, dim=-1)
                torch.save({"hidden": hidden, "layer_fracs": C.LAYER_FRACS,
                            "ids": batch["input_ids"][b, plens[b]:end].cpu(),
                            "topk_vals": tv.cpu().half(), "topk_idx": ti.cpu().int()},
                           C.TEACHER_FEATS / f"{r['id']}_{qn}.pt")
            del out, hs
        logging.info("[%d/%d] items done", min(c0 + args.bs_gen, len(todo)), len(todo))
    save_json(answers, C.TEACHER_ANSWERS)
    logging.info("finished. answers -> %s", C.TEACHER_ANSWERS)


if __name__ == "__main__":
    main()
