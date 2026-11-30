# ai-tts-stt-finetuner

Local **TTS** and **STT** fine-tuning and evaluation toolkit designed for clean, reproducible adaptation from **official pretrained checkpoints**.

## Repository Structure

```text
ai-tts-stt-finetuner/
├── tts/
│   ├── corpus_ko.py           # 120 distinct Korean conversational sentences (96 train / 14 val / 10 held-out test)
│   ├── generate_teacher.py    # Fish Speech S2 Pro offline teacher (supports 2-stage cross-lingual JP->KO bridge + multi-seed retry)
│   ├── asr_check.py           # OpenAI-compatible ASR CER gate (strict CER=0.0% Korean normalization)
│   ├── prepare_dataset.py     # Official Base speaker centroid extraction (0.6B & 1.7B) + Qwen 12Hz codec encoding
│   ├── train_qwen_tts.py      # Official pretrained Qwen3-TTS 0.6B / 1.7B CustomVoice LoRA + residual codec trainer
│   └── benchmark_compare.py   # 5-way held-out benchmark (Teacher vs 0.6B/1.7B before & after: CER, WeSpeaker cosine, RTF, VRAM)
├── stt/
│   ├── train_qwen_asr.py      # Qwen3-ASR LoRA fine-tuning (frozen audio encoder + thinker attention LoRA + held-out CER eval)
│   └── train_whisper.py       # Whisper LoRA fine-tuning + CTranslate2 int8 conversion + held-out CER eval
└── docs/
    └── benchmarks/
        └── 2026-11-29-miku-ko-0.6b-vs-1.7b.md
```

## TTS Pipeline (Cross-Lingual Distillation to Qwen3-TTS 0.6B & 1.7B)

Trains strictly from **official pretrained** `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` and `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` without inheriting any third-party fine-tunes.

Key design points:
- **Two-Stage Cross-Lingual Bridge**: Conditioning Fish Speech S2 Pro directly on Japanese reference clips produced only `10.8%` (13/120) `CER=0%` Korean clips. Bootstrapping 3 held-out `CER=0%` Korean pilot clips (`WeSpeaker >= 0.935` vs original JP references) as Stage-2 same-language anchors raised `CER=0%` yield to **`77.5%` (93/120)** — a **7.15×** gain.
- **Training/Inference Alignment**:
  - Applies `talker.text_projection` during training to match `generate_custom_voice()` prefill, verified by `check_public_prefix()` before step 1.
  - Fixes upstream residual codebook causal-shift loss by computing direct cross-entropy per aligned codebook head.
  - Installs the target speaker at codec row `3000` and verifies all preset speaker rows remain bit-for-bit unchanged via SHA-256.

### Quickstart (TTS)

```bash
# 1. Generate teacher audio (Stage-2 bridge mode) & filter with local Qwen3-ASR
python -m tts.generate_teacher \
  --root ./runs/miku-ko \
  --weights /path/to/fish-s2-pro \
  --refs-json /path/to/bridge-refs.json \
  --mode ko-bridge --seed 42

python -m tts.asr_check --root ./runs/miku-ko --asr-url http://127.0.0.1:12395/v1/audio/transcriptions --max-cer 0.0

# Optional retry pass for ASR-rejected clips
python -m tts.generate_teacher \
  --root ./runs/miku-ko \
  --weights /path/to/fish-s2-pro \
  --refs-json /path/to/bridge-refs.json \
  --mode ko-bridge --seed 1042 --retry-failed --drop-tag-on-retry
python -m tts.asr_check --root ./runs/miku-ko --max-cer 0.0

# 2. Extract official Base speaker centroids & encode Qwen 12Hz audio codes
python -m tts.prepare_dataset \
  --root ./runs/miku-ko \
  --source-refs-json /path/to/original-refs.json \
  --base-06b /path/to/Qwen3-TTS-12Hz-0.6B-Base \
  --base-17b /path/to/Qwen3-TTS-12Hz-1.7B-Base \
  --codec-path /path/to/Qwen3-TTS-12Hz-0.6B-CustomVoice/speech_tokenizer

# 3. Train official pretrained 0.6B and 1.7B CustomVoice students
python -m tts.train_qwen_tts \
  --root ./runs/miku-ko --size 0.6b --speaker miku \
  --pretrained-model /path/to/Qwen3-TTS-12Hz-0.6B-CustomVoice \
  --qwen-tts-repo /path/to/Qwen3-TTS \
  --steps 300 --eval-every 50 --accumulation 2

python -m tts.train_qwen_tts \
  --root ./runs/miku-ko --size 1.7b --speaker miku \
  --pretrained-model /path/to/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --qwen-tts-repo /path/to/Qwen3-TTS \
  --steps 300 --eval-every 50 --accumulation 2

# 4. Run 5-way held-out benchmark (Teacher vs 0.6B/1.7B before & after)
python -m tts.benchmark_compare \
  --root ./runs/miku-ko --speaker miku \
  --pretrained-06b /path/to/Qwen3-TTS-12Hz-0.6B-CustomVoice \
  --pretrained-17b /path/to/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --wespeaker-model /path/to/wespeaker_en_voxceleb_resnet34_LM.onnx \
  --asr-url http://127.0.0.1:12395/v1/audio/transcriptions
```

## STT Pipeline (Qwen3-ASR & Whisper LoRA)

```bash
# Qwen3-ASR LoRA fine-tuning (16 kHz mono WAV dataset with train/eval splits)
python stt/train_qwen_asr.py --job ./runs/stt-job --model Qwen/Qwen3-ASR-0.6B

# Whisper LoRA fine-tuning + CTranslate2 int8 export
python stt/train_whisper.py --job ./runs/whisper-job --model small
```

## Benchmark Results

See [docs/benchmarks/2026-11-29-miku-ko-0.6b-vs-1.7b.md](docs/benchmarks/2026-11-29-miku-ko-0.6b-vs-1.7b.md) for the full RTX 3090 comparison of `Qwen3-TTS-12Hz-0.6B` vs `1.7B` distilled from Fish Speech S2 Pro.
