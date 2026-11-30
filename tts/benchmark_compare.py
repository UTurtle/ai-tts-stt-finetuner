"""Benchmark held-out synthesis (Korean or English) across Teacher, Pretrained 0.6B/1.7B, and Fine-tuned 0.6B/1.7B."""
import argparse
import gc
import hashlib
import json
import time
from pathlib import Path
import librosa
import numpy as np
import sherpa_onnx
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

from tts.asr_check import build_transcriber, score_pair
from tts.train_qwen_tts import install_voice_row


def load_corpus(lang: str):
    if lang == "en":
        from tts.corpus_en import CORPUS
    else:
        from tts.corpus_ko import CORPUS
    return CORPUS


def run_qwen_variant(
    root: Path,
    variant: str,
    size: str,
    pretrained_path: Path,
    is_before: bool,
    speaker: str,
    voice_slot: int,
    lang: str,
    test_cases: list[dict],
):
    out_dir = root / "benchmark" / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = pretrained_path if is_before else (root / f"qwen3-tts-{size}-{speaker}")
    print(f"=== Benchmarking {variant} ({model_path}) ===", flush=True)

    torch.set_num_threads(4)
    torch.cuda.empty_cache()
    t_load = time.perf_counter()
    qwen = Qwen3TTSModel.from_pretrained(
        str(model_path), device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    if is_before:
        qwen.model.config.talker_config.spk_id[speaker] = voice_slot
        qwen.model.config.talker_config.spk_is_dialect[speaker] = False
        emb = torch.load(root / f"{speaker}-embedding-{size}.pt", weights_only=True).cuda()
        install_voice_row(qwen.model.talker.get_input_embeddings(), voice_slot, emb)
    load_seconds = time.perf_counter() - t_load

    warmup_text = "Hello, whenever you are ready we can get started." if lang == "en" else "안녕하세요, 준비가 되면 바로 시작할게요."
    with torch.inference_mode():
        qwen.generate_custom_voice(
            text=warmup_text,
            speaker=speaker,
            language="Auto",
            non_streaming_mode=True,
            max_new_tokens=120,
        )
    torch.cuda.synchronize()

    rows = []
    for case in test_cases:
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            wavs, sr = qwen.generate_custom_voice(
                text=case["text"],
                speaker=speaker,
                language="Auto",
                non_streaming_mode=True,
                max_new_tokens=320,
                do_sample=True,
                temperature=0.8,
                top_p=0.9,
                top_k=50,
            )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        audio = np.asarray(wavs[0], dtype=np.float32)
        wav_path = out_dir / f"{case['id']}.wav"
        sf.write(wav_path, audio, sr)
        dur = len(audio) / sr
        row = {
            "id": case["id"],
            "style": case["style"],
            "variant": variant,
            "text": case["text"],
            "audio": str(wav_path),
            "sample_rate": sr,
            "duration": round(dur, 3),
            "elapsed_seconds": round(elapsed, 3),
            "rtf": round(elapsed / max(dur, 1e-6), 3),
            "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 1024**3, 3),
            "sha256": hashlib.sha256(wav_path.read_bytes()).hexdigest(),
        }
        rows.append(row)
        print(f"  {variant} {case['id']}: dur={dur:.2f}s gen={elapsed:.2f}s rtf={row['rtf']:.3f}", flush=True)

    del qwen
    gc.collect()
    torch.cuda.empty_cache()

    agg_rtf = sum(r["elapsed_seconds"] for r in rows) / max(sum(r["duration"] for r in rows), 1e-6)
    summary = {
        "variant": variant,
        "size": size,
        "model_path": str(model_path),
        "load_seconds": round(load_seconds, 2),
        "aggregate_rtf": round(agg_rtf, 3),
        "mean_latency_s": round(sum(r["elapsed_seconds"] for r in rows) / len(rows), 3),
        "max_peak_allocated_gib": max(r["peak_allocated_gib"] for r in rows),
        "max_peak_reserved_gib": max(r["peak_reserved_gib"] for r in rows),
    }
    (out_dir / "manifest.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "timing.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows, summary


def score_asr(all_rows: list[dict], asr_url: str | None, asr_model_path: str | None, asr_model_name: str, lang: str):
    transcribe = build_transcriber(asr_url, asr_model_path, asr_model_name, lang)
    for row in all_rows:
        hyp = transcribe(row["audio"])
        sc = score_pair(row["text"], hyp, lang)
        row["asr_hypothesis"] = hyp
        row["char_errors"] = sc["errors"]
        row["target_chars"] = sc["target_units"]
        row["metric"] = sc["metric"]
        row["cer"] = sc["error_rate"]
        row["exact_match"] = sc["errors"] == 0


def score_speaker(root: Path, speaker: str, wespeaker_model: Path, all_rows: list[dict]):
    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(wespeaker_model), num_threads=2)
    )

    def embed(path: str) -> np.ndarray:
        wav, _ = librosa.load(path, sr=16000, mono=True)
        stream = extractor.create_stream()
        stream.accept_waveform(16000, wav.astype(np.float32).tolist())
        stream.input_finished()
        vec = np.asarray(extractor.compute(stream), dtype=np.float32)
        return vec / max(float(np.linalg.norm(vec)), 1e-12)

    ref_files = sorted((root / f"{speaker}_refs_24k").glob("*.wav"))
    ref_centroid = np.mean([embed(str(p)) for p in ref_files], axis=0)
    ref_centroid /= np.linalg.norm(ref_centroid)

    teacher_vecs = [embed(r["audio"]) for r in all_rows if r["variant"] == "teacher_fish_s2"]
    teacher_centroid = np.mean(teacher_vecs, axis=0)
    teacher_centroid /= np.linalg.norm(teacher_centroid)

    for row in all_rows:
        vec = embed(row["audio"])
        row["source_ref_cosine"] = round(float(ref_centroid @ vec), 4)
        row["teacher_cosine"] = round(float(teacher_centroid @ vec), 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--lang", choices=["ko", "en"], default="ko")
    parser.add_argument("--speaker", default="miku")
    parser.add_argument("--voice-slot", type=int, default=3000)
    parser.add_argument("--pretrained-06b", type=Path, required=True)
    parser.add_argument("--pretrained-17b", type=Path, required=True)
    parser.add_argument("--wespeaker-model", type=Path, required=True)
    parser.add_argument("--asr-url", default="http://127.0.0.1:12395/v1/audio/transcriptions")
    parser.add_argument("--asr-model-path", default=None, help="Optional local Qwen3-ASR path for in-process GPU ASR")
    parser.add_argument("--asr-model-name", default="Qwen/Qwen3-ASR-1.7B")
    args = parser.parse_args()

    corpus = load_corpus(args.lang)
    bench_dir = args.root / "benchmark"
    bench_dir.mkdir(parents=True, exist_ok=True)
    test_cases = [{"id": cid, "style": style, "text": text} for cid, split, style, _, text in corpus if split == "test"]
    teacher_manifest = {
        r["id"]: r for r in json.loads((args.root / "teacher-manifest.json").read_text(encoding="utf-8"))
    }

    all_rows, timings = [], {}

    teacher_rows = []
    for case in test_cases:
        tm = teacher_manifest[case["id"]]
        teacher_rows.append(
            {
                "id": case["id"],
                "style": case["style"],
                "variant": "teacher_fish_s2",
                "text": case["text"],
                "audio": tm["audio"],
                "sample_rate": tm["sample_rate"],
                "duration": tm["duration"],
                "elapsed_seconds": tm["gen_seconds"],
                "rtf": tm["rtf"],
                "peak_allocated_gib": 14.9,
                "peak_reserved_gib": 14.9,
            }
        )
    all_rows.extend(teacher_rows)
    timings["teacher_fish_s2"] = {
        "variant": "teacher_fish_s2",
        "aggregate_rtf": round(sum(r["elapsed_seconds"] for r in teacher_rows) / sum(r["duration"] for r in teacher_rows), 3),
        "mean_latency_s": round(sum(r["elapsed_seconds"] for r in teacher_rows) / len(teacher_rows), 3),
        "max_peak_allocated_gib": 14.9,
        "max_peak_reserved_gib": 14.9,
    }

    for variant, size, pretrained_path, is_before in [
        ("0.6b_before", "0.6b", args.pretrained_06b, True),
        ("0.6b_after", "0.6b", args.pretrained_06b, False),
        ("1.7b_before", "1.7b", args.pretrained_17b, True),
        ("1.7b_after", "1.7b", args.pretrained_17b, False),
    ]:
        rows, timing = run_qwen_variant(
            args.root, variant, size, pretrained_path, is_before, args.speaker, args.voice_slot, args.lang, test_cases
        )
        all_rows.extend(rows)
        timings[variant] = timing

    score_asr(all_rows, args.asr_url, args.asr_model_path, args.asr_model_name, args.lang)
    score_speaker(args.root, args.speaker, args.wespeaker_model, all_rows)

    variant_order = ["teacher_fish_s2", "0.6b_before", "0.6b_after", "1.7b_before", "1.7b_after"]
    table = []
    for v in variant_order:
        v_rows = [r for r in all_rows if r["variant"] == v]
        total_err = sum(r["char_errors"] for r in v_rows)
        total_units = sum(r["target_chars"] for r in v_rows)
        exact = sum(1 for r in v_rows if r["exact_match"])
        clean = [r for r in v_rows if r["duration"] <= 12.0]
        eos_miss = len(v_rows) - len(clean)
        clean_rtf = sum(r["elapsed_seconds"] for r in clean) / max(sum(r["duration"] for r in clean), 1e-6) if clean else 0.0
        clean_lat = sum(r["elapsed_seconds"] for r in clean) / len(clean) if clean else 0.0
        table.append(
            {
                "variant": v,
                "metric": v_rows[0]["metric"],
                "exact_matches": f"{exact}/{len(v_rows)}",
                "errors": f"{total_err}/{total_units}",
                "error_rate_pct": round(100.0 * total_err / max(total_units, 1), 2),
                "mean_source_ref_cosine": round(sum(r["source_ref_cosine"] for r in v_rows) / len(v_rows), 4),
                "mean_teacher_cosine": round(sum(r["teacher_cosine"] for r in v_rows) / len(v_rows), 4),
                "eos_misses": f"{eos_miss}/{len(v_rows)}",
                "aggregate_rtf": timings[v]["aggregate_rtf"],
                "clean_rtf": round(clean_rtf, 3),
                "mean_latency_s": timings[v]["mean_latency_s"],
                "clean_mean_latency_s": round(clean_lat, 3),
                "peak_vram_gib": timings[v]["max_peak_reserved_gib"],
            }
        )

    full_summary = {
        "lang": args.lang,
        "speaker": args.speaker,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unknown",
        "dataset": json.loads((args.root / "dataset-summary.json").read_text(encoding="utf-8")),
        "training": {
            "0.6b": json.loads((args.root / "training-0.6b" / "receipt.json").read_text(encoding="utf-8")),
            "1.7b": json.loads((args.root / "training-1.7b" / "receipt.json").read_text(encoding="utf-8")),
        },
        "benchmark_table": table,
        "per_clip_results": all_rows,
    }
    (bench_dir / "summary.json").write_text(json.dumps(full_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(table, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
