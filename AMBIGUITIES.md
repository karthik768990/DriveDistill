# Ambiguities in the project PDF (assumption made -> needs your confirmation)

| # | Ambiguity | Assumption currently in code |
|---|-----------|------------------------------|
| 1 | Figure says **IDD dataset (500 imgs)**, text says **BDD100K** | BDD100K. 100 videos x 5 frames = **500 imgs**; test = 30 videos x 5 = **150 GTs** (matches the PDF numbers) |
| 2 | BDD100K video files are named by hash, not `1.mp4`..`100.mp4` | Sort filenames, take first 100, number 1..100. Mapping is logged. Or do you have a pre-numbered set? |
| 3 (DECIDED: teacher = Qwen3-VL-32B-Instruct; Ollama qwen3:32b is text-only) | **Teacher 72B "pre-computed"** - who supplies the features? We have none, and a 72B model cannot run on Colab | `extract_teacher.py` generates them. Needs a big GPU node (or 4-bit 72B on ~48GB+, or a 7B stand-in). Are features given by the instructor? |
| 4 | Student "**< 3B**" but the PDF's own example Qwen2.5-VL-3B has ~3.75B params total | **DECIDED (user): Qwen2.5-VL-3B-Instruct**, as named in the PDF. Note the full model is ~3.75B params (LLM 3.09B) |
| 5 | "Teacher Size (GB)" in score | 72B x 2 bytes (bf16) = 146.8 GB. Student size = `get_memory_footprint()` of 4-bit model + LoRA |
| 6 | **BLEU reference**: only the Teacher's text exists, no human reference | Reference = Teacher answer; Teacher scores 1.0 against itself, so "accuracy drop" = 1 - Student BLEU. BLEU in the score = spatial-query corpus BLEU |
| 7 | How does a VLM produce **boxes for mAP**? | Student is given YOLO+ByteTrack proposals in the prompt and outputs JSON boxes (scores fixed to 1.0). Teacher mAP and YOLO-only mAP also printed |
| 8 | mAP **ground truth** source | HF mirror `epiphanicc/bdd100k` (BDD100K-MOT, MOTChallenge `gt.txt`, ONE merged vehicle class) -> mAP is class-agnostic. Official videos/labels are behind bdd-data.berkeley.edu login; 100 'val' sequences (5 fps frame folders) used instead of .mp4 |
| 9 | "Same tokenizer" feature alignment: hidden sizes differ (teacher 8192 vs student 2048) | Learned linear projector student->teacher dim, LayerNorm-standardised MSE at 2 depths (50%, 100%), plus optional CE on teacher text (`W_CE`) |
| 10 | Eval "offline on a laptop" with 4-bit bitsandbytes | Needs an NVIDIA GPU (bnb 4-bit). Base weights must be pre-downloaded locally; the adapter is applied on top |
| 11 | Deadline Dec 4 2026, today is Nov 28 | ~6 days: teacher extraction is the critical path |
