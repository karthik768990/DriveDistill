"""Step 3 (Colab): feature-based distillation into a 4-bit Student with LoRA.

Loss = W_FEAT * MSE(standardise(Proj(student_hidden)), standardise(teacher_hidden))   [per aligned layer]
     + W_CE   * CE(student logits, teacher answer tokens)                              [optional]

Only TRAIN-split samples (videos 1..70) are used.

usage (Colab T4):
  python train_distill.py
"""
import logging
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

import config as C
from common import build_queries, encode, load_json


def main():
    C.LOGS_DIR.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(C.LOGS_DIR / "train.log"), logging.StreamHandler()])
    random.seed(C.SEED)
    torch.manual_seed(C.SEED)

    manifest = [m for m in load_json(C.MANIFEST) if m["split"] == "train"]
    assert all(C.TRAIN_RANGE[0] <= m["video_idx"] <= C.TRAIN_RANGE[1] for m in manifest)
    answers = load_json(C.TEACHER_ANSWERS)
    items = [(m, qn) for m in manifest for qn in build_queries(m)
             if (C.TEACHER_FEATS / f"{m['id']}_{qn}.pt").exists()]
    logging.info("train samples=%d, (sample,query) items=%d", len(manifest), len(items))

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float16, llm_int8_skip_modules=["lm_head"])
    model = AutoModelForImageTextToText.from_pretrained(C.STUDENT_ID, quantization_config=bnb,
                                                        torch_dtype=torch.float16, device_map={"": 0})
    proc = AutoProcessor.from_pretrained(C.STUDENT_ID)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(r=C.LORA_R, lora_alpha=C.LORA_ALPHA, lora_dropout=C.LORA_DROPOUT,
                                             target_modules=C.LORA_TARGET_REGEX, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    model.config.use_cache = False

    # layer indices of the student matching the teacher's relative depths
    n_layers = model.config.get_text_config().num_hidden_layers
    s_idx = [round(f * n_layers) for f in C.LAYER_FRACS]
    s_dim = model.config.get_text_config().hidden_size
    t_dim = torch.load(C.TEACHER_FEATS / f"{items[0][0]['id']}_{items[0][1]}.pt")["hidden"].shape[-1]
    logging.info("student layers=%s dim=%d | teacher dim=%d", s_idx, s_dim, t_dim)

    # FitNets-style regressor: student hidden dim -> teacher hidden dim (training only, not shipped)
    proj = nn.ModuleList([nn.Linear(s_dim, t_dim) for _ in s_idx]).cuda().float()

    params = [p for p in model.parameters() if p.requires_grad] + list(proj.parameters())
    opt = torch.optim.AdamW(params, lr=C.LR, weight_decay=0.0)
    total_steps = C.EPOCHS * len(items) // C.GRAD_ACCUM
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=C.LR, total_steps=max(total_steps, 1),
                                                pct_start=0.1, anneal_strategy="cos")
    scaler = torch.cuda.amp.GradScaler()
    step = 0
    model.train()

    for ep in range(C.EPOCHS):
        random.shuffle(items)
        for k, (rec, qn) in enumerate(items):
            t = torch.load(C.TEACHER_FEATS / f"{rec['id']}_{qn}.pt")
            ans = answers[rec["id"]][qn]["answer"]
            img = Image.open(C.ROOT / rec["frame_path"]).convert("RGB")
            inputs, plen = encode(proc, img, build_queries(rec)[qn], ans)
            inputs = {a: b.cuda() for a, b in inputs.items()}
            ids = inputs["input_ids"]
            T = ids.shape[1] - plen
            assert torch.equal(ids[0, plen:].cpu(), t["ids"].long()), "tokenisation mismatch student vs teacher"

            with torch.autocast("cuda", dtype=torch.float16):
                out = model(**inputs, output_hidden_states=True, use_cache=False)
            feat_loss = 0.0
            for j, si in enumerate(s_idx):
                s = proj[j](out.hidden_states[si][0, plen:].float())
                tt = t["hidden"][j].cuda().float()
                feat_loss = feat_loss + F.mse_loss(F.layer_norm(s, s.shape[-1:]), F.layer_norm(tt, tt.shape[-1:]))
            feat_loss = feat_loss / len(s_idx)
            ce = F.cross_entropy(out.logits[0, plen - 1:-1].float(), ids[0, plen:]) if C.W_CE > 0 else 0.0
            loss = C.W_FEAT * feat_loss + C.W_CE * ce
            scaler.scale(loss / C.GRAD_ACCUM).backward()

            if (k + 1) % C.GRAD_ACCUM == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                if step < total_steps - 1:
                    sched.step()
                step += 1
                logging.info("ep %d step %d/%d loss=%.4f feat_mse=%.4f ce=%.4f lr=%.2e",
                             ep, step, total_steps, float(loss), float(feat_loss),
                             float(ce) if C.W_CE > 0 else 0.0, opt.param_groups[0]["lr"])

        C.ADAPTER_DIR.mkdir(exist_ok=True)
        model.save_pretrained(C.ADAPTER_DIR)          # LoRA adapter only
        torch.save(proj.state_dict(), C.LOGS_DIR / "projector.pt")
        logging.info("saved adapter after epoch %d -> %s", ep, C.ADAPTER_DIR)


if __name__ == "__main__":
    main()
