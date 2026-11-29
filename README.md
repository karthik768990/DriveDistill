# DriveDistill - Feature-based offline VLM distillation (BDD100K)

Pipeline: YOLOv11 + ByteTrack proposals -> Teacher (Qwen3-VL-32B-Instruct) hidden states saved offline ->
4-bit Student (Qwen2.5-VL-3B) + LoRA trained with MSE feature alignment -> offline `eval.py`.

```
prepare_data.py     step 1  split 70/30 (sequential), YOLOv11+ByteTrack, frames, GT   -> data/manifest.json
extract_teacher.py  step 2  teacher answers + hidden states + top-k logits (offline)  -> teacher_out/
train_distill.py    step 3  LoRA + MSE feature distillation (Colab)                   -> student_adapter/, logs/train.log
eval.py             step 4  offline eval: params, memory, mAP, BLEU/ROUGE, final score -> logs/eval.log
config.py / common.py  shared settings / helpers          AMBIGUITIES.md  open questions
```

## Run order (commands are in the chat; each takes >1 min)
1. `pip install -r requirements.txt` (Python 3.10-3.12 recommended; use a venv)
2. `python prepare_data.py --videos_dir ... --labels_dir ...`
3. `python extract_teacher.py --model ...`  (big GPU)
4. `python train_distill.py`  (any >=12 GB NVIDIA GPU; run here on an L40)
5. `HF_HUB_OFFLINE=1 python eval.py --base_model <local Qwen2.5-VL-3B-Instruct snapshot dir> --adapter student_adapter`

## Submission (Google Classroom)
- All `.py` files + `requirements.txt` + `README.md` + `AMBIGUITIES.md`
- `student_adapter/` (adapter_model.safetensors + adapter_config.json, < 100 MB)
- `logs/` : `prepare_data.log`, `teacher_extract.log`, `train.log`, `eval.log`, `eval_results.json`
- `data/manifest.json` (split, proposals, GT) and `teacher_out/answers.json` (small); NOT the multi-GB `teacher_out/feats/`

## Server quick start (teacher extraction on a 40 GB GPU)
```bash
git clone https://github.com/karthik768990/DriveDistill && cd DriveDistill
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python fetch_data.py                                  # ~2 GB of BDD100K-MOT val sequences -> raw/bdd100k
python prepare_data.py --videos_dir raw/bdd100k       # YOLOv11 + ByteTrack -> data/manifest.json (500 samples)
python extract_teacher.py --load_4bit --bs_gen 32 --bs_feat 4   # Qwen3-VL-32B teacher -> teacher_out/
zip -r teacher_out.zip teacher_out                    # bring this back to the training machine
```
Dataset frames/labels are NOT stored in this repo (BDD100K licence: non-commercial research use).

## Results (150 test images, videos 71-100, fully offline)
| Metric | Value |
|---|---|
| Student loaded params | 3,761,995,776 logical (2,041,397,248 4-bit packed elements) |
| Student memory footprint | 2.377 GB (4-bit NF4 + LoRA) |
| LoRA adapter on disk | 29.5 MB |
| Vehicle mAP@[.5:.95] / mAP@.5 (student) | 0.1087 / 0.1952 |
| Vehicle mAP@[.5:.95] (teacher / YOLO-only) | 0.1254 / 0.1835 |
| Spatial query BLEU / ROUGE-L vs teacher | 0.3817 / 0.4523 (drop 0.6183 / 0.5477) |
| Describe query BLEU / ROUGE-L vs teacher | 0.3030 / 0.4043 |
| **Final score** | 66.8 / 2.377 = 28.10 x (0.6 x 0.1087 + 0.4 x 0.3817) = **6.124** |

Training: 3 epochs x 1050 items, 393 optimiser steps, feature MSE 2.00 -> ~0.28; all answer tokens matched the teacher's exactly (no resampling needed). Full logs in `logs/train.log`, `logs/eval.log`.
