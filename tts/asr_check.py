"""Verify generated teacher clips (Korean or English) with local Qwen3-ASR (HTTP or in-process) and compute CER/WER."""
import argparse
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

CONTRACTIONS = {
    "can't": "cannot", "couldn't": "could not", "don't": "do not", "didn't": "did not",
    "won't": "will not", "it's": "it is", "that's": "that is", "i'm": "i am",
    "i've": "i have", "you're": "you are", "we're": "we are", "let's": "let us",
    "i'll": "i will", "you'll": "you will", "we'll": "we will", "they'll": "they will",
    "there's": "there is", "what's": "what is", "today's": "today is",
}


def norm_ko(text: str) -> str:
    return "".join(re.findall(r"[가-힣a-zA-Z0-9]", text.lower()))


def norm_en_words(text: str) -> list[str]:
    t = text.lower().replace("’", "'").replace("—", " ").replace("-", " ")
    for short, full in CONTRACTIONS.items():
        t = re.sub(rf"\b{re.escape(short)}\b", full, t)
    return re.findall(r"[a-z0-9]+", t)


def edit_distance(a, b) -> int:
    if a == b:
        return 0
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev if ca == cb else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def score_pair(target: str, hypothesis: str, lang: str) -> dict:
    if lang == "en":
        t_tok = norm_en_words(target)
        h_tok = norm_en_words(hypothesis)
        dist = edit_distance(t_tok, h_tok)
        rate = dist / max(len(t_tok), 1)
        return {"errors": dist, "target_units": len(t_tok), "error_rate": round(rate, 5), "metric": "wer"}
    t_tok = norm_ko(target)
    h_tok = norm_ko(hypothesis)
    dist = edit_distance(t_tok, h_tok)
    rate = dist / max(len(t_tok), 1)
    return {"errors": dist, "target_units": len(t_tok), "error_rate": round(rate, 5), "metric": "cer"}


def build_transcriber(asr_url: str | None, asr_model_path: str | None, asr_model_name: str, lang: str):
    if asr_model_path:
        import torch
        from qwen_asr import Qwen3ASRModel

        lang_name = "English" if lang == "en" else "Korean"
        model = Qwen3ASRModel.from_pretrained(
            asr_model_path,
            dtype=torch.bfloat16,
            device_map="cuda:0",
            max_inference_batch_size=1,
            max_new_tokens=256,
        )

        def transcribe(audio_path: str) -> str:
            return model.transcribe(audio=audio_path, language=lang_name)[0].text

        return transcribe

    def transcribe_http(audio_path: str) -> str:
        out = subprocess.check_output(
            [
                "curl",
                "-sS",
                asr_url,
                "-F",
                f"file=@{audio_path};type=audio/wav",
                "-F",
                f"model={asr_model_name}",
                "-F",
                f"language={lang}",
            ],
            text=True,
        )
        return json.loads(out).get("text", "")

    return transcribe_http


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--lang", choices=["ko", "en"], default="ko")
    parser.add_argument("--asr-url", default="http://127.0.0.1:12395/v1/audio/transcriptions")
    parser.add_argument("--asr-model-path", default=None, help="Optional local Qwen3-ASR path for in-process GPU ASR")
    parser.add_argument("--asr-model-name", default="Qwen/Qwen3-ASR-1.7B")
    parser.add_argument("--max-cer", type=float, default=0.0, help="Maximum allowed CER (ko) or WER (en); 0.0 = exact match")
    args = parser.parse_args()

    manifest = json.loads((args.root / "teacher-manifest.json").read_text(encoding="utf-8"))
    asr_path = args.root / "teacher-asr.json"
    prev_by_key = {}
    if asr_path.exists():
        for row in json.loads(asr_path.read_text(encoding="utf-8")):
            if row.get("sha256"):
                prev_by_key[(row["id"], row["sha256"])] = row

    need_asr = any((r["id"], r["sha256"]) not in prev_by_key for r in manifest)
    transcribe = build_transcriber(args.asr_url, args.asr_model_path, args.asr_model_name, args.lang) if need_asr else None

    results = []
    for idx, row in enumerate(manifest, 1):
        key = (row["id"], row["sha256"])
        if key in prev_by_key:
            item = prev_by_key[key]
            item["accept_for_training"] = item["cer"] <= args.max_cer
            results.append(item)
            continue
        hyp = transcribe(row["audio"])
        sc = score_pair(row["text"], hyp, args.lang)
        item = {
            "id": row["id"],
            "split": row["split"],
            "style": row["style"],
            "seed": row["seed"],
            "sha256": row["sha256"],
            "target": row["text"],
            "hypothesis": hyp,
            "char_errors": sc["errors"],
            "target_chars": sc["target_units"],
            "metric": sc["metric"],
            "cer": sc["error_rate"],
            "accept_for_training": sc["error_rate"] <= args.max_cer,
        }
        results.append(item)
        asr_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        status = "PASS" if item["accept_for_training"] else f"FAIL({sc['metric']}={sc['error_rate']:.3f})"
        print(f"[{idx}/{len(manifest)}] {row['id']} {status} | hyp={hyp}", flush=True)

    asr_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    by_split = Counter((r["split"], r["accept_for_training"]) for r in results)
    accepted = sum(1 for r in results if r["accept_for_training"])
    print(f"SUMMARY: accepted={accepted}/{len(results)} ({100*accepted/max(len(results),1):.1f}%) splits={dict(by_split)}", flush=True)


if __name__ == "__main__":
    main()
