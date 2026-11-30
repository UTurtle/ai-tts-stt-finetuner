# ai-tts-stt-finetuner

Clean, reproducible local **TTS** and **STT** fine-tuning & benchmarking toolkit built on **official pretrained checkpoints**.

- **TTS**: Distill an expressive offline teacher (**Fish Speech S2 Pro**, ~15 GiB VRAM) into lightweight **Qwen3-TTS-12Hz `0.6B` (2.25 GiB VRAM)** and **`1.7B` (4.2–5.0 GiB VRAM)** CustomVoice models in **2.5–3.8 minutes** on a single GPU, with strict ASR gating (`WER/CER = 0%`) and a **2-stage cross-lingual bridge** trick for cross-lingual voice transfer.
- **STT**: Local **Qwen3-ASR** and **Whisper** LoRA fine-tuning (with CTranslate2 `int8` export and held-out CER evaluation).

---

## Key Highlights & Benchmarks

### 1. English Distillation (`LibriSpeech 1272` Public Domain, 31s Ref → 0.6B vs 1.7B, H100 NVL)
Full report + audio samples: [docs/benchmarks/2026-11-30-en-lib1272-0.6b-vs-1.7b.md](docs/benchmarks/2026-11-30-en-lib1272-0.6b-vs-1.7b.md)

| Variant | Held-Out ASR Exact | English WER | WeSpeaker Cosine (vs Fish Teacher) | EOS Misses | RTF (PyTorch SDPA) | Peak VRAM |
| --- | --- | --- | --- | --- | --- | --- |
| `teacher_fish_s2` | 10/10 | 0.00% (0/152) | 0.9233 | 0/10 | 1.779 | 14.90 GiB |
| `0.6b_before` (Base emb only) | 9/10 | 1.32% (2/152) | 0.8035 | 0/10 | 0.968 | 2.30 GiB |
| **`0.6b_after` (Fine-tuned, 2.5m)** | **10/10** | **0.00% (0/152)** | **0.8901** (+0.087) | **0/10** | 1.321 | **2.26 GiB** |
| `1.7b_before` (Base emb only) | 9/10 | 1.32% (2/152) | 0.7998 | 0/10 | 1.134 | 4.20 GiB |
| **`1.7b_after` (Fine-tuned, 2.6m)** | **10/10** | **0.00% (0/152)** | **0.8806** (+0.081) | **0/10** | 1.428 | **4.21 GiB** |

#### Listen to the English Samples (CC-BY-4.0 / LibriVox Public Domain)
Source reference clip: [`source_ref_lib1272.mp3`](docs/samples/en/source_ref_lib1272.mp3)

| Sentence | Fish Teacher | 0.6B Before | **0.6B After** | 1.7B Before | **1.7B After** |
| --- | --- | --- | --- | --- | --- |
| `te_001` *"Welcome back! I was waiting for you. What should we talk about today?"* | [mp3](docs/samples/en/te_001_teacher_fish_s2.mp3) | [mp3](docs/samples/en/te_001_0.6b_before.mp3) | **[mp3](docs/samples/en/te_001_0.6b_after.mp3)** | [mp3](docs/samples/en/te_001_1.7b_before.mp3) | **[mp3](docs/samples/en/te_001_1.7b_after.mp3)** |
| `te_004` *"This lightweight model responds quickly enough to use in real-time voice chat."* | [mp3](docs/samples/en/te_004_teacher_fish_s2.mp3) | [mp3](docs/samples/en/te_004_0.6b_before.mp3) | **[mp3](docs/samples/en/te_004_0.6b_after.mp3)** | [mp3](docs/samples/en/te_004_1.7b_before.mp3) | **[mp3](docs/samples/en/te_004_1.7b_after.mp3)** |
| `te_005` *"We did it! The exact voice we were aiming for finally came to life!"* | [mp3](docs/samples/en/te_005_teacher_fish_s2.mp3) | [mp3](docs/samples/en/te_005_0.6b_before.mp3) | **[mp3](docs/samples/en/te_005_0.6b_after.mp3)** | [mp3](docs/samples/en/te_005_1.7b_before.mp3) | **[mp3](docs/samples/en/te_005_1.7b_after.mp3)** |
| `te_007` *"You have been through a lot today. Set your worries down and get some real rest tonight."* | [mp3](docs/samples/en/te_007_teacher_fish_s2.mp3) | [mp3](docs/samples/en/te_007_0.6b_before.mp3) | **[mp3](docs/samples/en/te_007_0.6b_after.mp3)** | [mp3](docs/samples/en/te_007_1.7b_before.mp3) | **[mp3](docs/samples/en/te_007_1.7b_after.mp3)** |

---

### 2. Cross-Lingual JP→KO Distillation (28s JP Ref → Korean, RTX 3090)
Full report: [docs/benchmarks/2026-11-29-miku-ko-0.6b-vs-1.7b.md](docs/benchmarks/2026-11-29-miku-ko-0.6b-vs-1.7b.md) *(metrics only; no third-party copyrighted audio distributed)*

- **Two-Stage Cross-Lingual Bridge (7.15× Yield Jump)**: Conditioning Fish Speech S2 Pro directly on 28s of Japanese reference audio yielded only **13/120 (10.8%)** `CER=0%` Korean clips. Bootstrapping 3 disjoint held-out `CER=0%` Korean pilot clips (`WeSpeaker 0.935–0.939` vs original JP refs) as Stage-2 anchors jumped exact-match yield to **93/120 (77.5%)**.
- **Students Beat Teacher on Korean Pronunciation**:

| Variant | Held-Out ASR Exact | Korean CER | WeSpeaker Cosine (vs Orig JP Ref) | WeSpeaker Cosine (vs Fish Teacher) | EOS Misses | Peak VRAM |
| --- | --- | --- | --- | --- | --- | --- |
| `teacher_fish_s2` | 7/10 | 7.69% (18/234) | 0.9176 | 0.9627 | 0/10 | 15.07 GiB |
| `0.6b_before` (Base emb only) | 9/10 | 2.14% (5/234) | 0.7996 | 0.7951 | 0/10 | 2.31 GiB |
| **`0.6b_after` (Fine-tuned, 3.5m)** | **9/10** | **0.85% (2/234)** | **0.9200** | 0.9079 | **0/10** | **2.25 GiB** |
| `1.7b_before` (Base emb only) | 9/10 | 0.43% (1/234) | 0.8473 | 0.8231 | 0/10 | 4.25 GiB |
| **`1.7b_after` (Fine-tuned, 3.8m)** | **9/10** | **0.43% (1/234)** | 0.8751 | **0.9224** | 1/10 | **5.03 GiB** |

---

## Upstream Qwen3-TTS Fine-Tuning Fixes Included

`tts/train_qwen_tts.py` fixes two subtle training/inference mismatches present in upstream examples:
1. **Text projection alignment**: Applies `talker.text_projection(...)` during training to match `generate_custom_voice()` prefill, and asserts exact BF16 numerical match via `check_public_prefix()` before step 1.
2. **Residual codebook loss alignment**: Computes direct cross-entropy per aligned codebook head (`targets[:, 1:]`) conditioned on previous-frame hidden states instead of applying causal label shifting across already-aligned codebook heads.
3. **Preset speaker preservation**: Installs the new speaker at codec row `3000` and verifies all other codec/preset rows remain bit-for-bit unchanged via SHA-256 after LoRA merge.

---

## Repository Structure

```text
ai-tts-stt-finetuner/
├── tts/
│   ├── corpus_en.py           # 120 distinct English conversational sentences (96 train / 14 val / 10 test)
│   ├── corpus_ko.py           # 120 distinct Korean conversational sentences (96 train / 14 val / 10 test)
│   ├── generate_teacher.py    # Fish Speech S2 Pro offline teacher (direct & cross-lingual bridge + multi-seed retry)
│   ├── asr_check.py           # Qwen3-ASR strict WER/CER gate (HTTP endpoint or in-process GPU model)
│   ├── prepare_dataset.py     # Official Base speaker centroid extraction (0.6B & 1.7B) + Qwen 12Hz codec encoding
│   ├── train_qwen_tts.py      # Official pretrained Qwen3-TTS 0.6B / 1.7B CustomVoice LoRA + residual codec trainer
│   └── benchmark_compare.py   # 5-way held-out benchmark (Teacher vs 0.6B/1.7B before & after)
├── stt/
│   ├── train_qwen_asr.py      # Qwen3-ASR LoRA fine-tuning (frozen audio encoder + thinker attention LoRA)
│   └── train_whisper.py       # Whisper LoRA fine-tuning + CTranslate2 int8 conversion
└── docs/
    ├── benchmarks/            # Full reproducible English & Cross-Lingual Korean benchmark reports
    └── samples/en/            # Public Domain / CC-BY-4.0 LibriSpeech 1272 comparison MP3 samples
```

---

## Quickstart

### TTS Distillation (`--lang en` or `--lang ko`)

```bash
# 1. Generate teacher audio & filter strictly at WER/CER = 0.0%
python -m tts.generate_teacher \
  --root ./runs/my-voice --weights /path/to/fish-s2-pro \
  --refs-json /path/to/refs.json --lang en --mode direct --seed 42

python -m tts.asr_check \
  --root ./runs/my-voice --lang en \
  --asr-model-path /path/to/Qwen3-ASR-1.7B --max-cer 0.0

# Optional retry pass for ASR-rejected clips
python -m tts.generate_teacher \
  --root ./runs/my-voice --weights /path/to/fish-s2-pro \
  --refs-json /path/to/refs.json --lang en --mode direct \
  --seed 1042 --retry-failed --drop-tag-on-retry
python -m tts.asr_check \
  --root ./runs/my-voice --lang en \
  --asr-model-path /path/to/Qwen3-ASR-1.7B --max-cer 0.0

# 2. Extract official Base speaker centroids & encode Qwen 12Hz audio codes
python -m tts.prepare_dataset \
  --root ./runs/my-voice --source-refs-json /path/to/refs.json --speaker my_voice \
  --base-06b /path/to/Qwen3-TTS-12Hz-0.6B-Base \
  --base-17b /path/to/Qwen3-TTS-12Hz-1.7B-Base \
  --codec-path /path/to/Qwen3-TTS-12Hz-0.6B-CustomVoice/speech_tokenizer

# 3. Fine-tune official pretrained 0.6B and 1.7B CustomVoice models
python -m tts.train_qwen_tts \
  --root ./runs/my-voice --size 0.6b --speaker my_voice \
  --pretrained-model /path/to/Qwen3-TTS-12Hz-0.6B-CustomVoice \
  --qwen-tts-repo /path/to/Qwen3-TTS --steps 300 --eval-every 50 --accumulation 2

python -m tts.train_qwen_tts \
  --root ./runs/my-voice --size 1.7b --speaker my_voice \
  --pretrained-model /path/to/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --qwen-tts-repo /path/to/Qwen3-TTS --steps 300 --eval-every 50 --accumulation 2

# 4. Run 5-way held-out benchmark
python -m tts.benchmark_compare \
  --root ./runs/my-voice --lang en --speaker my_voice \
  --pretrained-06b /path/to/Qwen3-TTS-12Hz-0.6B-CustomVoice \
  --pretrained-17b /path/to/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --wespeaker-model /path/to/wespeaker_en_voxceleb_resnet34_LM.onnx \
  --asr-model-path /path/to/Qwen3-ASR-1.7B
```

### STT LoRA Fine-Tuning

```bash
# Qwen3-ASR LoRA fine-tuning (16 kHz mono WAV dataset with train/eval splits)
python stt/train_qwen_asr.py --job ./runs/stt-job --model Qwen/Qwen3-ASR-0.6B

# Whisper LoRA fine-tuning + CTranslate2 int8 export
python stt/train_whisper.py --job ./runs/whisper-job --model small
```

---

## License & Attribution
- Code: [MIT License](LICENSE).
- English demo reference audio (`docs/samples/en/source_ref_lib1272.mp3`): derived from **LibriSpeech `dev-clean` Speaker `1272`** (Panayotov et al., 2015, CC-BY-4.0 / LibriVox Public Domain).
- Pretrained model weights (`Qwen3-TTS`, `Qwen3-ASR`, `Fish Speech S2 Pro`, `Whisper`) are not distributed in this repository and remain subject to their respective upstream licenses.
