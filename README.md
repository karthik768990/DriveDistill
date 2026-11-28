# DriveDistill - Feature-based offline VLM distillation (BDD100K)

Pipeline: YOLOv11 + ByteTrack proposals -> Teacher (Qwen2.5-VL-72B) hidden states saved offline ->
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
4. `python train_distill.py`  (Colab T4)
5. `python eval.py --base_model <local student dir> --adapter student_adapter`

## Submission (Google Classroom)
- All `.py` files + `requirements.txt` + `README.md` + `AMBIGUITIES.md`
- `student_adapter/` (adapter_model.safetensors + adapter_config.json, < 100 MB)
- `logs/` : `prepare_data.log`, `teacher_extract.log`, `train.log`, `eval.log`, `eval_results.json`
- `data/manifest.json` (split, proposals, GT) and `teacher_out/answers.json` (small); NOT the multi-GB `teacher_out/feats/`
