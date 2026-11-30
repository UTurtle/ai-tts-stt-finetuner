"""Prepare Qwen 12Hz codec dataset and official Base speaker centroids (0.6B & 1.7B) from ASR-accepted clips."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
import librosa
import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel, Qwen3TTSTokenizer


def validate_no_leakage(rows):
    seen = {}
    for row in rows:
        key = row["text"].strip().lower()
        if key in seen and seen[key] != row["split"]:
            raise ValueError(f"Sentence leak across splits: {row['id']}")
        seen[key] = row["split"]


def extract_speaker_embeddings(root: Path, ref_paths_24k: list[Path], base_models: dict[str, Path], speaker: str):
    meta = {}
    for size, base_dir in base_models.items():
        if not base_dir:
            continue
        print(f"Extracting {speaker} speaker centroid from official pretrained {size} Base ({base_dir})", flush=True)
        qwen = Qwen3TTSModel.from_pretrained(
            str(base_dir), device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        embs = []
        with torch.inference_mode():
            for path in ref_paths_24k:
                audio, sr = sf.read(path, dtype="float32")
                assert sr == 24000 and audio.ndim == 1
                emb = qwen.model.extract_speaker_embedding(audio, sr).detach().cpu().float()
                embs.append(emb)
        raw = torch.stack(embs)
        mean_norm = raw.norm(dim=-1).mean()
        unit = torch.nn.functional.normalize(raw, dim=-1).mean(dim=0)
        centroid = torch.nn.functional.normalize(unit, dim=0) * mean_norm
        out_pt = root / f"{speaker}-embedding-{size}.pt"
        torch.save(centroid, out_pt)
        meta[size] = {
            "path": str(out_pt),
            "shape": list(centroid.shape),
            "norm": round(float(centroid.norm()), 4),
            "source_base": str(base_dir),
            "references": [str(p) for p in ref_paths_24k],
        }
        del qwen
        torch.cuda.empty_cache()
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source-refs-json", type=Path, required=True, help="Original speaker references JSON")
    parser.add_argument("--speaker", default="miku")
    parser.add_argument("--base-06b", type=Path, default=None, help="Official Qwen3-TTS-12Hz-0.6B-Base path or HF ID")
    parser.add_argument("--base-17b", type=Path, default=None, help="Official Qwen3-TTS-12Hz-1.7B-Base path or HF ID")
    parser.add_argument("--codec-path", type=Path, required=True, help="Path to Qwen3-TTS speech_tokenizer directory")
    args = parser.parse_args()

    if not args.base_06b and not args.base_17b:
        raise ValueError("Provide at least one of --base-06b or --base-17b")

    torch.set_num_threads(4)
    manifest = json.loads((args.root / "teacher-manifest.json").read_text(encoding="utf-8"))
    asr_rows = json.loads((args.root / "teacher-asr.json").read_text(encoding="utf-8"))
    checks = {r["id"]: r for r in asr_rows}
    if len(checks) != len(manifest):
        raise ValueError(f"ASR incomplete: {len(checks)} vs {len(manifest)}")

    refs_dir = args.root / f"{args.speaker}_refs_24k"
    refs_dir.mkdir(exist_ok=True)
    refs_info = json.loads(args.source_refs_json.read_text(encoding="utf-8"))
    ref_paths_24k = []
    for ref in refs_info:
        wav, _ = librosa.load(ref["audio"], sr=24000, mono=True)
        out = refs_dir / f"{ref['id']}.wav"
        sf.write(out, wav.astype(np.float32), 24000)
        ref_paths_24k.append(out)
    primary_ref_24k = str(ref_paths_24k[0])

    base_models = {"0.6b": args.base_06b, "1.7b": args.base_17b}
    emb_meta = extract_speaker_embeddings(args.root, ref_paths_24k, base_models, args.speaker)

    accepted = []
    for row in manifest:
        if row["split"] == "test":
            continue
        chk = checks[row["id"]]
        if not chk["accept_for_training"]:
            continue
        wav_path = Path(row["audio"])
        if hashlib.sha256(wav_path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"SHA mismatch on {row['id']}")
        accepted.append(
            {
                "id": row["id"],
                "split": row["split"],
                "style": row["style"],
                "text": row["text"],
                "audio": str(wav_path),
                "ref_audio": primary_ref_24k,
                "duration": row["duration"],
                "sha256": row["sha256"],
                "cer": chk["cer"],
            }
        )
    validate_no_leakage(accepted)

    codec = Qwen3TTSTokenizer.from_pretrained(str(args.codec_path), device_map="cuda:0")
    out_jsonl = args.root / "dataset-with-codes.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as stream:
        for start in range(0, len(accepted), 4):
            batch = accepted[start : start + 4]
            result = codec.encode([r["audio"] for r in batch])
            for row, codes in zip(batch, result.audio_codes, strict=True):
                if codes.ndim != 2 or codes.shape[1] != 16 or codes.shape[0] == 0:
                    raise ValueError(f"Unexpected Qwen codec shape for {row['id']}: {codes.shape}")
                row["audio_codes"] = codes.cpu().tolist()
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"Encoded {start + len(batch)}/{len(accepted)}", flush=True)

    counts = {
        split: dict(Counter(r["style"] for r in accepted if r["split"] == split))
        for split in ("train", "validation")
    }
    summary = {
        "speaker": args.speaker,
        "accepted_train_val": len(accepted),
        "train_count": sum(1 for r in accepted if r["split"] == "train"),
        "validation_count": sum(1 for r in accepted if r["split"] == "validation"),
        "counts_by_style": counts,
        "accepted_audio_seconds": round(sum(r["duration"] for r in accepted), 2),
        "excluded_ids": [r["id"] for r in manifest if r["split"] != "test" and not checks[r["id"]]["accept_for_training"]],
        "heldout_test_ids": [r["id"] for r in manifest if r["split"] == "test"],
        "speaker_embeddings": emb_meta,
    }
    (args.root / "dataset-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DATASET READY:", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
