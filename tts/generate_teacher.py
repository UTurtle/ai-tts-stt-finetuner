"""Resumable Fish Speech S2 Pro offline teacher generator (Korean or English, bridge + multi-seed retry)."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import torchaudio

from fish_speech.models.text2semantic.inference import (
    DualARTransformer,
    decode_one_token_ar,
    decode_to_audio,
    generate_long,
    load_codec_model,
)


def load_corpus(lang: str):
    if lang == "en":
        from tts.corpus_en import CORPUS
    else:
        from tts.corpus_ko import CORPUS
    return CORPUS


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Output experiment directory")
    parser.add_argument("--weights", type=Path, required=True, help="Path to Fish Speech S2 Pro weights directory")
    parser.add_argument(
        "--refs-json",
        type=Path,
        required=True,
        help="JSON list of reference clips: [{'id': ..., 'audio': '/path/to.wav', 'text': '...'}]",
    )
    parser.add_argument("--lang", choices=["ko", "en"], default="ko")
    parser.add_argument("--ref-ids", nargs="*", default=None, help="Optional subset of reference IDs to use")
    parser.add_argument("--mode", default="direct", choices=["direct", "jp-direct", "ko-bridge"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--retry-failed", action="store_true", help="Only regenerate clips rejected by ASR")
    parser.add_argument("--drop-tag-on-retry", action="store_true", help="Fallback to plain tag on retry")
    args = parser.parse_args()

    corpus = load_corpus(args.lang)
    torch.set_num_threads(4)
    args.root.mkdir(parents=True, exist_ok=True)
    wav_dir = args.root / "teacher_wavs"
    wav_dir.mkdir(exist_ok=True)
    manifest_path = args.root / "teacher-manifest.json"
    asr_path = args.root / "teacher-asr.json"

    existing = {}
    if manifest_path.exists():
        for row in json.loads(manifest_path.read_text(encoding="utf-8")):
            existing[row["id"]] = row

    accepted_ids = set()
    if args.retry_failed and asr_path.exists():
        for row in json.loads(asr_path.read_text(encoding="utf-8")):
            if row.get("accept_for_training"):
                accepted_ids.add(row["id"])

    todo = []
    for cid, split, style, tag, text in corpus:
        if args.retry_failed:
            if cid in accepted_ids:
                continue
            eff_tag = "" if args.drop_tag_on_retry else tag
            todo.append((cid, split, style, eff_tag, text))
        else:
            if cid in existing and Path(existing[cid]["audio"]).exists():
                continue
            todo.append((cid, split, style, tag, text))

    if not todo:
        print("Nothing to generate; all target clips already done.", flush=True)
        return

    all_refs = json.loads(args.refs_json.read_text(encoding="utf-8"))
    if args.ref_ids:
        by_id = {r["id"]: r for r in all_refs}
        refs = [by_id[rid] for rid in args.ref_ids]
    else:
        refs = all_refs

    gen_temp = args.temperature if args.temperature is not None else (0.75 if args.mode in ("direct", "ko-bridge") else 1.0)
    gen_top_p = args.top_p if args.top_p is not None else (0.8 if args.mode in ("direct", "ko-bridge") else 0.9)
    print(f"Generating {len(todo)} clips (lang={args.lang}, mode={args.mode}, seed={args.seed}, retry_failed={args.retry_failed})", flush=True)

    t0 = time.perf_counter()
    codec = load_codec_model(args.weights / "codec.pth", "cuda", torch.bfloat16)

    prompt_text, prompt_tokens, ref_ids = [], [], []
    for ref in refs:
        audio, sr = sf.read(ref["audio"], dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=-1)
        wav = torchaudio.functional.resample(
            torch.from_numpy(audio).to("cuda"), sr, codec.sample_rate
        )
        lengths = torch.tensor([wav.numel()], device="cuda", dtype=torch.long)
        codes, code_lengths = codec.encode(wav[None, None].to(torch.bfloat16), lengths)
        prompt_text.append("<|speaker:0|>" + ref["text"])
        prompt_tokens.append(codes[0, :, : code_lengths[0]].cpu())
        ref_ids.append(f"{args.mode}:{ref['id']}")

    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("cuda"):
            model = DualARTransformer.from_pretrained(args.weights, load_weights=True, max_length=4096)
    finally:
        torch.set_default_dtype(old_dtype)

    model = model.to(device="cuda", dtype=torch.bfloat16).eval()
    model.fixed_temperature = torch.tensor(0.7, device="cuda")
    model.fixed_top_p = torch.tensor(0.7, device="cuda")
    model.fixed_repetition_penalty = torch.tensor(1.5, device="cuda")
    model._cache_setup_done = False
    print(f"Loaded Fish S2 Pro in {time.perf_counter() - t0:.2f}s", flush=True)

    for idx, (cid, split, style, tag, text) in enumerate(todo, 1):
        out_path = wav_dir / f"{cid}.wav"
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
        t_gen = time.perf_counter()
        chunks = []
        for response in generate_long(
            model=model,
            device="cuda",
            decode_one_token=decode_one_token_ar,
            text="<|speaker:0|>" + tag + text,
            num_samples=1,
            max_new_tokens=420,
            top_p=gen_top_p,
            top_k=30,
            temperature=gen_temp,
            compile=False,
            iterative_prompt=False,
            prompt_text=prompt_text,
            prompt_tokens=prompt_tokens,
        ):
            if response.action == "sample":
                chunks.append(response.codes)
        if not chunks:
            print(f"WARNING: empty codes for {cid}", flush=True)
            continue
        codes = torch.cat(chunks, dim=1)
        audio = decode_to_audio(codes.to("cuda"), codec).float().cpu().numpy()
        gen_sec = time.perf_counter() - t_gen
        if not np.isfinite(audio).all() or audio.size == 0 or np.max(np.abs(audio)) < 1e-5:
            print(f"WARNING: invalid waveform for {cid}", flush=True)
            continue

        sf.write(out_path, audio, codec.sample_rate)
        decoded, sr = sf.read(out_path)
        duration = len(decoded) / sr
        item = {
            "id": cid,
            "split": split,
            "style": style,
            "tag": tag,
            "text": text,
            "audio": str(out_path),
            "lang": args.lang,
            "reference_mode": args.mode,
            "references": ref_ids,
            "seed": args.seed,
            "sample_rate": sr,
            "duration": round(duration, 3),
            "gen_seconds": round(gen_sec, 2),
            "rtf": round(gen_sec / max(duration, 1e-6), 3),
            "peak": round(float(np.max(np.abs(decoded))), 5),
            "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
        }
        existing[cid] = item
        ordered = [existing[r[0]] for r in corpus if r[0] in existing]
        manifest_path.write_text(json.dumps(ordered, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[{idx}/{len(todo)}] {cid} ({split}/{style}) dur={duration:.2f}s gen={gen_sec:.2f}s", flush=True)


if __name__ == "__main__":
    main()
