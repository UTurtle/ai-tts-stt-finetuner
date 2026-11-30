"""Whisper LoRA training on private WAVs; held-out CPU inference evaluation."""
import argparse
import gc
import json
import os
from pathlib import Path
import random
import subprocess
import time
import unicodedata
import wave


def normalized(text):
    return ''.join(c for c in unicodedata.normalize('NFKC', text).lower() if c.isalnum())


def distance(reference, hypothesis):
    previous = list(range(len(hypothesis)+1))
    for i, a in enumerate(reference, 1):
        current = [i]
        for j, b in enumerate(hypothesis, 1):
            current.append(min(current[-1]+1, previous[j]+1, previous[j-1]+(a != b)))
        previous = current
    return previous[-1]


def run(job, model_name):
    import numpy as np
    import torch
    from faster_whisper import WhisperModel
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    from peft import LoraConfig, get_peft_model

    status_path = job/'status.json'
    state = json.loads(status_path.read_text(encoding='utf-8'))
    def update(**values):
        state.update(values)
        temporary = status_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(state, ensure_ascii=False), encoding='utf-8')
        temporary.chmod(0o600); temporary.replace(status_path)
    rows = json.loads((job/'samples/dataset.json').read_text(encoding='utf-8'))
    def audio(row):
        with wave.open(str(job/'samples'/row['audio']), 'rb') as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
                raise ValueError('16 kHz mono PCM WAV가 필요합니다.')
            return np.frombuffer(wav.readframes(wav.getnframes()), dtype='<i2').astype(np.float32)/32768
    evaluation = [r for r in rows if r['split'] == 'eval']
    def evaluate(model):
        transcriber = WhisperModel(model, device='cpu', compute_type='int8', cpu_threads=2)
        results = []
        errors = total = 0
        for row in evaluation:
            segments, _ = transcriber.transcribe(audio(row), language='ko', beam_size=1)
            text = ''.join(s.text for s in segments).strip()
            reference, hypothesis = normalized(row['text']), normalized(text)
            errors += distance(reference, hypothesis); total += len(reference)
            results.append({'reference':row['text'], 'recognized':text})
        del transcriber; gc.collect()
        return errors/max(1,total), results
    if not torch.cuda.is_available(): raise ValueError('학습용 NVIDIA GPU를 찾지 못했습니다.')
    torch.set_num_threads(2)
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    while True:
        free, total = torch.cuda.mem_get_info()
        if free >= 6*1024**3: break
        update(state='waiting', message='GPU 여유 메모리 6 GB를 기다립니다. 다른 작업은 종료하지 않습니다.')
        time.sleep(5)
    torch.cuda.set_per_process_memory_fraction(min(.25, 6*1024**3/total))
    update(state='evaluating', message=f'평가용 {len(evaluation)}개로 기본 모델 인식률을 확인합니다.')
    before_cer, before = evaluate(model_name)
    update(state='loading', before_cer=before_cer, message='공개 기본 모델을 내려받고 개인화 학습을 준비합니다.')
    source = f'openai/whisper-{model_name}'
    processor = WhisperProcessor.from_pretrained(source, language='korean', task='transcribe', token=False)
    model = WhisperForConditionalGeneration.from_pretrained(source, use_safetensors=True, token=False)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=.05, target_modules=['q_proj','v_proj'], bias='none'))
    model.to('cuda'); model.train()
    training = []
    for row in rows:
        if row['split'] != 'train': continue
        features = processor.feature_extractor(audio(row), sampling_rate=16000, return_tensors='pt').input_features
        labels = processor.tokenizer(row['text'], return_tensors='pt').input_ids
        if labels[0,0].item() == model.config.decoder_start_token_id: labels = labels[:,1:]
        training.append((features, labels))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    scaler = torch.amp.GradScaler('cuda')
    order = list(range(len(training))); random.shuffle(order)
    update(state='training', message=f'학습용 {len(training)}개로 Whisper LoRA를 학습합니다. 평가용 녹음은 학습에 넣지 않습니다.')
    steps = max(80, (len(training) + 3) // 4)
    update(total=steps)
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]['lr'] = 1e-4 * min(1., (step+1)/5) * max(.1, 1-step/steps)
        losses = []
        for batch in range(4):
            position = (step*4+batch) % len(order)
            if position == 0: random.shuffle(order)
            features, labels = training[order[position]]
            with torch.autocast('cuda', dtype=torch.float16):
                loss = model(input_features=features.to('cuda'), labels=labels.to('cuda')).loss / 4
            if not torch.isfinite(loss): raise ValueError('학습 손실이 유효하지 않습니다. 녹음과 문장을 확인해 주세요.')
            scaler.scale(loss).backward(); losses.append(loss.item()*4)
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.)
        scaler.step(optimizer); scaler.update()
        update(step=step+1, loss=sum(losses)/4, message=f'개인 목소리 학습 {step+1}/{steps}')
    update(state='converting', message='학습 모델을 CPU 음성 인식 형식으로 변환합니다.')
    model.save_pretrained(job/'adapter', safe_serialization=True)
    merged = model.merge_and_unload(); merged.to('cpu')
    merged.save_pretrained(job/'merged', safe_serialization=True)
    processor.save_pretrained(job/'merged')
    del optimizer, model, merged, training; gc.collect(); torch.cuda.empty_cache()
    import ctranslate2
    ctranslate2.converters.TransformersConverter(str(job/'merged'), copy_files=['tokenizer.json','preprocessor_config.json']).convert(str(job/'model'), quantization='int8')
    update(state='evaluating', message=f'학습에 사용하지 않은 {len(evaluation)}개 녹음으로 결과를 비교합니다.')
    after_cer, after = evaluate(str(job/'model'))
    report = {'before_cer':before_cer, 'after_cer':after_cer, 'improved':after_cer < before_cer,
              'samples':[{'reference':a['reference'],'before':a['recognized'],'after':b['recognized']} for a,b in zip(before,after)]}
    report_path = job/'evaluation.json'
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8'); report_path.chmod(0o600)
    update(state='ready', **report, message='학습이 완료됐습니다. 평가를 확인한 뒤 학습 모델을 적용할 수 있습니다.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--model', choices=['tiny','base','small'], required=True)
    args = parser.parse_args()
    if os.name != 'nt': os.umask(0o077); os.nice(5)
    try: run(args.job, args.model)
    except Exception:
        import traceback
        traceback.print_exc()
        path = args.job/'status.json'
        status = json.loads(path.read_text(encoding='utf-8'))
        status.update(state='error', message='학습이 실패했습니다. 개인 서버의 학습 로그를 확인해 주세요. 기본 STT는 유지됩니다.')
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(status, ensure_ascii=False), encoding='utf-8'); temporary.replace(path)
        raise SystemExit(1)
