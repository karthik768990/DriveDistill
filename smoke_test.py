"""Quick GPU sanity check of the student pipeline with a synthetic frame + fake teacher features.
No dataset needed.  usage: python smoke_test.py
"""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

import config as C
from common import build_queries, encode, parse_detections

dt = C.compute_dtype()
rec = {"proposals": [{"track_id": 1, "label": "car", "bbox": [100, 200, 300, 300]},
                     {"track_id": 2, "label": "bus", "bbox": [320, 150, 600, 330]}]}
img = Image.new("RGB", (C.IMG_W, C.IMG_H), (90, 90, 90))
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=dt, llm_int8_skip_modules=["lm_head"])
model = AutoModelForImageTextToText.from_pretrained(C.STUDENT_ID, quantization_config=bnb, dtype=dt, device_map={"": 0})
proc = AutoProcessor.from_pretrained(C.STUDENT_ID)
print("footprint GB:", model.get_memory_footprint() / 1e9)
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
model = get_peft_model(model, LoraConfig(r=C.LORA_R, lora_alpha=C.LORA_ALPHA, target_modules=C.LORA_TARGET_REGEX,
                                         task_type="CAUSAL_LM"))
model.print_trainable_parameters()
tc = model.config.get_text_config()
print("layers", tc.num_hidden_layers, "dim", tc.hidden_size)

q = build_queries(rec)["spatial"]
ans = "The car is to the left of the bus."
inputs, plen = encode(proc, img, q, ans)
inputs = {k: v.cuda() for k, v in inputs.items()}
T = inputs["input_ids"].shape[1] - plen
print("answer tokens:", T)
with torch.autocast("cuda", dtype=dt):
    out = model(**inputs, output_hidden_states=True, use_cache=False)
idx = [round(f * tc.num_hidden_layers) for f in C.LAYER_FRACS]
proj = nn.ModuleList([nn.Linear(tc.hidden_size, 3584) for _ in idx]).cuda().float()
loss = 0
for j, i in enumerate(idx):
    s = proj[j](out.hidden_states[i][0, plen:].float())
    t = torch.randn(T, 3584, device="cuda")
    loss = loss + F.mse_loss(F.layer_norm(s, s.shape[-1:]), F.layer_norm(t, t.shape[-1:]))
loss = loss + F.cross_entropy(out.logits[0, plen - 1:-1].float(), inputs["input_ids"][0, plen:])
loss.backward()
print("loss", float(loss), "| peak VRAM GB", torch.cuda.max_memory_allocated() / 1e9)

model.save_pretrained("logs/_smoke_adapter")
mb = sum(os.path.getsize(f"logs/_smoke_adapter/{f}") for f in os.listdir("logs/_smoke_adapter")) / 1e6
print("adapter MB:", mb)

model.eval()
p, pl = encode(proc, img, build_queries(rec)["detect"])
with torch.no_grad():
    g = model.generate(**{k: v.cuda() for k, v in p.items()}, max_new_tokens=80, do_sample=False)
txt = proc.batch_decode(g[:, pl:], skip_special_tokens=True)[0]
print("generated:", txt)
print("parsed:", parse_detections(txt))
print("SMOKE OK")
