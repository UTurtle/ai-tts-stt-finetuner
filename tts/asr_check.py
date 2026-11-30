"""Verify generated Korean teacher clips with local Qwen3-ASR-1.7B and compute normalized CER."""
import argparse
import json
import re
import subprocess
from collections import Counter
from pathlib import Path


def norm_ko(text: str) -> str:
    return "".join(re.findall(r"[가-힣a-zA-Z0-9]", text.lower()))


def edit_distance(a: str, b: str) -> int:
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--asr-url", default="http://127.0.0.1:12395/v1/audio/transcriptions")
    parser.add_argument("--max-cer", type=float, default=0.0, help="0.0 requires 100% character exact match")
    args = parser.parse_args()

    manifest = json.loads((args.root / "teacher-manifest.json").read_text(encoding="utf-8"))
    asr_path = args.root / "teacher-asr.json"
    prev_by_key = {}
    if asr_path.exists():
        for row in json.loads(asr_path.read_text(encoding="utf-8")):
            if row.get("sha256"):
                prev_by_key[(row["id"], row["sha256"])] = row

    results = []
    for idx, row in enumerate(manifest, 1):
        key = (row["id"], row["sha256"])
        if key in prev_by_key:
            item = prev_by_key[key]
            item["accept_for_training"] = item["cer"] <= args.max_cer
            results.append(item)
            continue
        out = subprocess.check_output(
            [
                "curl",
                "-sS",
                args.asr_url,
                "-F",
                f"file=@{row['audio']};type=audio/wav",
                "-F",
                "model=Qwen/Qwen3-ASR-1.7B",
                "-F",
                "language=ko",
            ],
            text=True,
        )
        hyp = json.loads(out).get("text", "")
        t_norm = norm_ko(row["text"])
        h_norm = norm_ko(hyp)
        dist = edit_distance(t_norm, h_norm)
        cer = dist / max(len(t_norm), 1)
        item = {
            "id": row["id"],
            "split": row["split"],
            "style": row["style"],
            "seed": row["seed"],
            "sha256": row["sha256"],
            "target": row["text"],
            "hypothesis": hyp,
            "char_errors": dist,
            "target_chars": len(t_norm),
            "cer": round(cer, 5),
            "accept_for_training": cer <= args.max_cer,
        }
        results.append(item)
        asr_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        status = "PASS" if item["accept_for_training"] else f"FAIL(cer={cer:.3f})"
        print(f"[{idx}/{len(manifest)}] {row['id']} {status} | hyp={hyp}", flush=True)

    asr_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    by_split = Counter((r["split"], r["accept_for_training"]) for r in results)
    accepted = sum(1 for r in results if r["accept_for_training"])
    print(f"SUMMARY: accepted={accepted}/{len(results)} ({100*accepted/max(len(results),1):.1f}%) splits={dict(by_split)}", flush=True)


if __name__ == "__main__":
    main()
