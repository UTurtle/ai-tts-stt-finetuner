"""Fine-tune official pretrained Qwen3-TTS-12Hz (0.6B or 1.7B CustomVoice) with LoRA + residual codec adaptation."""
import argparse
import hashlib
import json
import math
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file, save_file
from qwen_tts import Qwen3TTSModel

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def validate_splits(rows):
    seen = {}
    for row in rows:
        key = row["text"].strip().lower()
        if key in seen and seen[key] != row["split"]:
            raise ValueError("Sentence leak between train and validation")
        seen[key] = row["split"]


def install_voice_row(embedding, slot: int, voice: torch.Tensor):
    if voice.shape != embedding.weight[slot].shape:
        raise ValueError(f"Voice shape {voice.shape} != embedding row {embedding.weight[slot].shape}")
    with torch.no_grad():
        embedding.weight[slot].copy_(voice.to(embedding.weight))


def build_cached_dataset_class(qwen_tts_repo: Path):
    sys.path.insert(0, str(qwen_tts_repo / "finetuning"))
    from dataset import TTSDataset

    class CachedDataset(TTSDataset):
        def __init__(self, rows, processor, config):
            super().__init__(rows, processor, config)
            self.items = []
            mel = super().__getitem__(0)["ref_mel"]
            for row in rows:
                ids = self._tokenize_texts(self._build_assistant_text(row["text"]))[:, :-5]
                self.items.append(
                    {
                        "text_ids": ids,
                        "audio_codes": torch.tensor(row["audio_codes"], dtype=torch.long),
                        "ref_mel": mel,
                    }
                )

        def __getitem__(self, index):
            return self.items[index]

    return CachedDataset


def input_embeddings(talker, batch, voice):
    ids = batch["input_ids"]
    text = talker.text_projection(talker.get_text_embeddings()(ids[:, :, 0]))
    text = text * batch["text_embedding_mask"]
    codec = talker.get_input_embeddings()(ids[:, :, 1]) * batch["codec_embedding_mask"]
    codec = codec.clone()
    codec[:, 6, :] = voice.to(codec)
    result = text + codec
    for group in range(1, 16):
        residual = talker.code_predictor.get_input_embeddings()[group - 1](batch["codec_ids"][:, :, group])
        result = result + residual * batch["codec_mask"].unsqueeze(-1)
    return result


def previous_codec_states(hidden, codec_mask):
    return hidden[:, :-1][codec_mask[:, 1:]]


def residual_codebook_loss(logits, targets):
    return torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1))


def loss_for_batch(talker, batch, voice):
    embeds = input_embeddings(talker, batch, voice)
    output = talker(
        inputs_embeds=embeds,
        attention_mask=batch["attention_mask"],
        labels=batch["codec_0_labels"],
        output_hidden_states=True,
        use_cache=False,
    )
    hidden = previous_codec_states(output.hidden_states[0][-1], batch["codec_mask"])
    targets = batch["codec_ids"][batch["codec_mask"]]
    sub_logits, _ = talker.forward_sub_talker_finetune(targets, hidden)
    sub_loss = residual_codebook_loss(sub_logits, targets[:, 1:])
    return output.loss + 0.3 * sub_loss


def to_device(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


def check_public_prefix(qwen, dataset, voice, speaker: str, output_path: Path):
    row = dataset.data_list[0]
    batch = to_device(dataset.collate_fn([dataset[0]]), qwen.model.device)

    class Captured(Exception):
        pass

    captured = {}
    original = qwen.model.talker.generate

    def capture(*args, **kwargs):
        captured["embeds"] = kwargs["inputs_embeds"].detach()
        raise Captured()

    qwen.model.talker.generate = capture
    try:
        qwen.generate_custom_voice(text=row["text"], speaker=speaker, language="Auto", non_streaming_mode=True)
    except Captured:
        pass
    finally:
        qwen.model.talker.generate = original

    if not captured:
        raise RuntimeError("Could not capture public generation prefix")
    with torch.no_grad():
        expected = input_embeddings(qwen.model.talker, batch, voice)[:, : captured["embeds"].shape[1]]
    torch.testing.assert_close(expected, captured["embeds"], rtol=0.02, atol=0.015625)
    max_err = float((expected - captured["embeds"]).abs().max())
    output_path.write_text(
        json.dumps({"passed": True, "shape": list(expected.shape), "max_absolute_error": max_err}, indent=2),
        encoding="utf-8",
    )
    print(f"Prefix alignment verified: shape={list(expected.shape)} max_err={max_err:.6f}", flush=True)


def codec_hash(embedding_weight: torch.Tensor, voice_slot: int) -> str:
    keep = torch.cat([embedding_weight[:voice_slot], embedding_weight[voice_slot + 1 :]], dim=0)
    return hashlib.sha256(keep.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def evaluate(talker, loader, voice) -> float:
    talker.eval()
    losses = []
    with torch.no_grad():
        for batch in loader:
            losses.append(float(loss_for_batch(talker, to_device(batch, voice.device), voice)))
    if not losses or not all(math.isfinite(v) for v in losses):
        raise ValueError("Non-finite or empty validation loss")
    return sum(losses) / len(losses)


def save_checkpoint(talker, voice, out_dir: Path, step: int, val_loss: float, speaker: str) -> Path:
    target = out_dir / f"checkpoint-{step}"
    target.mkdir(parents=True, exist_ok=True)
    talker.model.save_pretrained(target / "adapter")
    extra = {f"{speaker}_voice": voice.detach().cpu().contiguous()}
    for i, emb in enumerate(talker.code_predictor.get_input_embeddings()):
        extra[f"codec_input_{i}"] = emb.weight.detach().cpu().contiguous()
    save_file(extra, str(target / "extras.safetensors"))
    (target / "receipt.json").write_text(
        json.dumps({"step": step, "validation_loss": val_loss}, indent=2), encoding="utf-8"
    )
    return target


def save_merged_model(qwen, base: Path, output: Path, speaker: str, voice_slot: int):
    config = json.loads((base / "config.json").read_text(encoding="utf-8"))
    config["talker_config"]["spk_id"][speaker] = voice_slot
    config["talker_config"]["spk_is_dialect"][speaker] = False
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    state = {k: v.detach().cpu().contiguous() for k, v in qwen.model.state_dict().items()}
    save_file(state, str(output / "model.safetensors"))
    for name in ["generation_config.json", "preprocessor_config.json", "tokenizer_config.json", "vocab.json", "merges.txt"]:
        shutil.copy2(base / name, output / name)
    shutil.copytree(base / "speech_tokenizer", output / "speech_tokenizer", dirs_exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--size", choices=["0.6b", "1.7b"], required=True)
    parser.add_argument("--pretrained-model", type=Path, required=True, help="Official pretrained CustomVoice directory")
    parser.add_argument("--qwen-tts-repo", type=Path, required=True, help="Local checkout of official Qwen3-TTS repo")
    parser.add_argument("--speaker", default="miku")
    parser.add_argument("--voice-slot", type=int, default=3000)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--accumulation", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    args = parser.parse_args()

    CachedDataset = build_cached_dataset_class(args.qwen_tts_repo)
    out_dir = args.root / f"training-{args.size}"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    rows = [json.loads(line) for line in (args.root / "dataset-with-codes.jsonl").read_text(encoding="utf-8").splitlines()]
    validate_splits(rows)
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "validation"]
    if len(train_rows) < 20 or len(val_rows) < 4:
        raise ValueError(f"Insufficient dataset rows: train={len(train_rows)}, val={len(val_rows)}")

    torch.manual_seed(42)
    random.seed(42)
    torch.set_num_threads(4)

    base = args.pretrained_model
    print(f"=== Training official pretrained Qwen3-TTS {args.size} CustomVoice ({base}) ===", flush=True)
    qwen = Qwen3TTSModel.from_pretrained(str(base), device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa")
    model = qwen.model
    model.config.talker_config.spk_id[args.speaker] = args.voice_slot
    model.config.talker_config.spk_is_dialect[args.speaker] = False

    voice_init = torch.load(args.root / f"{args.speaker}-embedding-{args.size}.pt", weights_only=True)
    voice = torch.nn.Parameter(voice_init.to("cuda", dtype=torch.float32))
    install_voice_row(model.talker.get_input_embeddings(), args.voice_slot, voice)
    original_codec_hash = codec_hash(model.talker.get_input_embeddings().weight, args.voice_slot)

    train_ds = CachedDataset(train_rows, qwen.processor, model.config)
    val_ds = CachedDataset(val_rows, qwen.processor, model.config)
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, collate_fn=train_ds.collate_fn)
    val_loader = DataLoader(val_ds, batch_size=1, collate_fn=val_ds.collate_fn)

    model.eval()
    check_public_prefix(qwen, train_ds, voice, args.speaker, out_dir / "prefix-verification.json")

    for param in model.parameters():
        param.requires_grad = False
    model.talker.model = get_peft_model(
        model.talker.model,
        LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, target_modules=TARGETS, bias="none"),
    )
    for emb in model.talker.code_predictor.get_input_embeddings():
        emb.weight.requires_grad = True
    model.talker.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    params = [p for p in model.parameters() if p.requires_grad] + [voice]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    baseline = evaluate(model.talker, val_loader, voice)
    best_loss = baseline
    best_path = None
    best_step = 0
    history = []
    val_history = [{"step": 0, "validation_loss": baseline}]
    iterator = iter(train_loader)
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    print(
        json.dumps(
            {
                "event": "baseline",
                "size": args.size,
                "validation_loss": round(baseline, 5),
                "train_count": len(train_rows),
                "val_count": len(val_rows),
                "style_counts": dict(Counter(r["style"] for r in train_rows)),
                "trainable_parameters": sum(p.numel() for p in params),
            }
        ),
        flush=True,
    )

    for step in range(1, args.steps + 1):
        model.talker.train()
        model.talker.code_predictor.eval()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for _ in range(args.accumulation):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(train_loader)
                batch = next(iterator)
            loss = loss_for_batch(model.talker, to_device(batch, voice.device), voice)
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite training loss at step {step}")
            (loss / args.accumulation).backward()
            losses.append(float(loss.detach()))
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        if not math.isfinite(grad_norm):
            raise ValueError(f"Non-finite gradient at step {step}")
        rate = min(step / 20, 1.0) * max(0.1, 1 - (step - 20) / max(1, args.steps - 20))
        for group in optimizer.param_groups:
            group["lr"] = args.lr * rate
        optimizer.step()

        entry = {
            "step": step,
            "loss": round(sum(losses) / len(losses), 5),
            "gradient_norm": round(grad_norm, 4),
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(entry)
        if step % 10 == 0:
            print(json.dumps(entry), flush=True)
            (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        if step % args.eval_every == 0 or step == args.steps:
            val_loss = evaluate(model.talker, val_loader, voice)
            ckpt = save_checkpoint(model.talker, voice, out_dir, step, val_loss, args.speaker)
            val_history.append({"step": step, "validation_loss": val_loss})
            print(json.dumps({"event": "validation", "size": args.size, "step": step, "loss": round(val_loss, 5)}), flush=True)
            if val_loss < best_loss:
                best_loss = val_loss
                best_path = ckpt
                best_step = step

    if best_path is None:
        raise RuntimeError(f"No checkpoint improved held-out validation loss for {args.size}")

    state = load_file(str(best_path / "adapter" / "adapter_model.safetensors"))
    set_peft_model_state_dict(model.talker.model, state)
    extra = load_file(str(best_path / "extras.safetensors"))
    with torch.no_grad():
        voice.copy_(extra[f"{args.speaker}_voice"].to(voice))
        for i, emb in enumerate(model.talker.code_predictor.get_input_embeddings()):
            emb.weight.copy_(extra[f"codec_input_{i}"].to(emb.weight))

    selected_loss = evaluate(model.talker, val_loader, voice)
    if abs(selected_loss - best_loss) > 1e-4:
        raise ValueError(f"Validation changed on reload: {selected_loss} vs {best_loss}")

    model.talker.model = model.talker.model.merge_and_unload()
    install_voice_row(model.talker.get_input_embeddings(), args.voice_slot, voice)
    if codec_hash(model.talker.get_input_embeddings().weight, args.voice_slot) != original_codec_hash:
        raise ValueError("Preset codec rows were unexpectedly altered")

    merged_loss = evaluate(model.talker, val_loader, voice)
    if merged_loss > best_loss + 0.1:
        raise ValueError(f"Adapter merge degraded validation loss: {merged_loss} vs {best_loss}")

    merged_dir = args.root / f"qwen3-tts-{args.size}-{args.speaker}"
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merged_dir.mkdir(parents=True)
    save_merged_model(qwen, base, merged_dir, args.speaker, args.voice_slot)

    elapsed = time.perf_counter() - start
    receipt = {
        "size": args.size,
        "pretrained_source": str(base),
        "merged_model": str(merged_dir),
        "speaker": args.speaker,
        "voice_slot": args.voice_slot,
        "baseline_validation_loss": round(baseline, 5),
        "selected_step": best_step,
        "selected_checkpoint": str(best_path),
        "selected_validation_loss": round(selected_loss, 5),
        "merged_validation_loss": round(merged_loss, 5),
        "validation_loss_drop_pct": round(100.0 * (baseline - merged_loss) / baseline, 2),
        "validation_curve": val_history,
        "steps": args.steps,
        "accumulation": args.accumulation,
        "lr": args.lr,
        "train_count": len(train_rows),
        "validation_count": len(val_rows),
        "elapsed_seconds": round(elapsed, 2),
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 1024**3, 3),
        "trainable_parameters": sum(p.numel() for p in params),
        "preset_codec_rows_unchanged": True,
        "prefix_verified": True,
    }
    (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print("TRAINING COMPLETE:", json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
