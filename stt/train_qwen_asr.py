"""Personal Qwen3-ASR LoRA; transcripts/recordings stay on the private server."""
import argparse
import gc
import importlib.util
import json
import os
from pathlib import Path
import random
import time
import wave


def training_target(row, eos=''):
    # Mixed Korean/English speech keeps Korean as the primary language.
    language='English' if row.get('language')=='English' else 'Korean'
    return f"language {language}<asr_text>"+row['text']+eos


def save_personal_model(asr, job):
    asr.model.thinker.save_pretrained(job/'adapter',safe_serialization=True)
    asr.model.thinker=asr.model.thinker.merge_and_unload()
    # The public checkpoint combines greedy decoding with temperature=1e-6.
    # Transformers accepts it for inference but rejects it during export.
    for model in (asr.model,asr.model.thinker):
        if not model.generation_config.do_sample:model.generation_config.temperature=1.0
    asr.model.save_pretrained(job/'model',safe_serialization=True)
    asr.processor.save_pretrained(job/'model')


def run(job, source):
    import numpy as np
    import torch
    from qwen_asr import Qwen3ASRModel
    from peft import LoraConfig, get_peft_model
    spec=importlib.util.spec_from_file_location('whisper_training',Path(__file__).with_name('train_whisper.py'))
    metrics=importlib.util.module_from_spec(spec);spec.loader.exec_module(metrics)
    state=json.loads((job/'status.json').read_text(encoding='utf-8'))
    def update(**values):
        state.update(values)
        temporary=job/'status.tmp'
        temporary.write_text(json.dumps(state,ensure_ascii=False),encoding='utf-8')
        temporary.chmod(0o600);temporary.replace(job/'status.json')
    rows=json.loads((job/'samples/dataset.json').read_text(encoding='utf-8'))
    def audio(row):
        with wave.open(str(job/'samples'/row['audio']),'rb') as wav:
            if (wav.getnchannels(),wav.getsampwidth(),wav.getframerate())!=(1,2,16000):
                raise ValueError('16 kHz mono PCM WAV가 필요합니다.')
            return np.frombuffer(wav.readframes(wav.getnframes()),dtype='<i2').astype(np.float32)/32768
    if not torch.cuda.is_available():raise ValueError('학습용 NVIDIA GPU가 필요합니다.')
    torch.set_num_threads(2)
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    while torch.cuda.mem_get_info()[0]<6*1024**3:
        update(state='waiting',message='GPU 여유 메모리 6 GB를 기다립니다. 다른 작업은 종료하지 않습니다.')
        time.sleep(5)
    update(state='loading',message='Qwen3-ASR 0.6B 모델을 불러옵니다.')
    asr=Qwen3ASRModel.from_pretrained(source,dtype=torch.bfloat16,device_map='cuda',
        attn_implementation='sdpa',max_inference_batch_size=1,max_new_tokens=256)
    evaluation=[row for row in rows if row['split']=='eval']
    train_count=sum(row['split']=='train' for row in rows)
    eval_count=len(evaluation)
    def evaluate():
        asr.model.eval();results=[];errors=total=0
        with torch.inference_mode():
            for row in evaluation:
                text=asr.transcribe(audio=(audio(row),16000),language=None)[0].text.strip()
                reference,hypothesis=metrics.normalized(row['text']),metrics.normalized(text)
                errors+=metrics.distance(reference,hypothesis);total+=len(reference)
                results.append({'reference':row['text'],'recognized':text})
        return errors/max(1,total),results
    update(state='evaluating',message=f'평가용 {eval_count}개로 기본 Qwen ASR 인식률을 확인합니다.')
    before_cer,before=evaluate()
    update(before_cer=before_cer)
    # Adapt text decoder attention, keeping the pretrained audio encoder frozen.
    asr.model.thinker=get_peft_model(asr.model.thinker,LoraConfig(r=8,lora_alpha=16,
        lora_dropout=.05,target_modules=r'model\.layers\.\d+\.self_attn\.(q_proj|v_proj)',bias='none'))
    asr.model.thinker.config.use_cache=False
    processor=asr.processor
    training=[]
    for row in rows:
        if row['split']!='train':continue
        prefix=processor.apply_chat_template([{'role':'system','content':''},
            {'role':'user','content':[{'type':'audio','audio':''}]}],add_generation_prompt=True,tokenize=False)
        target=training_target(row,processor.tokenizer.eos_token or '')
        wav=audio(row)
        inputs=processor(text=[prefix+target],
            audio=[wav],return_tensors='pt',padding=True)
        prefix_inputs=processor(text=[prefix],audio=[wav],return_tensors='pt',padding=True)
        labels=inputs['input_ids'].clone()
        labels[:,:int(prefix_inputs['attention_mask'].sum())]=-100
        labels[inputs['attention_mask']==0]=-100
        inputs['labels']=labels
        training.append(inputs)
    optimizer=torch.optim.AdamW([p for p in asr.model.parameters() if p.requires_grad],lr=3e-5)
    order=list(range(len(training)));random.shuffle(order)
    update(state='training',message=f'학습용 {train_count}개로 Qwen ASR LoRA를 학습합니다. 평가용 {eval_count}개는 학습에 넣지 않습니다.')
    asr.model.train()
    steps = max(80, (len(training) + 3) // 4)
    update(total=steps)
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]['lr']=3e-5*min(1.,(step+1)/5)*max(.1,1-step/steps)
        losses=[]
        for batch in range(4):
            position=(step*4+batch)%len(order)
            if position==0:random.shuffle(order)
            inputs={k:v.to('cuda',dtype=torch.bfloat16) if v.is_floating_point() else v.to('cuda')
                    for k,v in training[order[position]].items()}
            loss=asr.model.thinker(**inputs).loss/4
            if not torch.isfinite(loss):raise ValueError('학습 손실이 유효하지 않습니다.')
            loss.backward();losses.append(loss.item()*4)
        torch.nn.utils.clip_grad_norm_([p for p in asr.model.parameters() if p.requires_grad],1.)
        optimizer.step()
        update(step=step+1,loss=sum(losses)/4,message=f'Qwen 개인 목소리 학습 {step+1}/{steps}')
    update(state='evaluating',message=f'학습에 사용하지 않은 {eval_count}개 녹음으로 개선 여부를 비교합니다.')
    asr.model.thinker.config.use_cache=True
    after_cer,after=evaluate()
    update(state='converting',message='Qwen 개인 모델을 저장합니다.')
    save_personal_model(asr,job)
    report={'before_cer':before_cer,'after_cer':after_cer,'improved':after_cer<before_cer,
        'samples':[{'reference':a['reference'],'before':a['recognized'],'after':b['recognized']}
                   for a,b in zip(before,after)]}
    (job/'evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    update(state='ready', **report, message='학습이 완료됐습니다. 평가를 확인한 뒤 학습 모델을 적용할 수 있습니다.')
    del optimizer,asr,training;gc.collect();torch.cuda.empty_cache()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--job',type=Path,required=True)
    parser.add_argument('--model',default='Qwen/Qwen3-ASR-0.6B')
    args=parser.parse_args()
    if os.name!='nt':os.umask(0o077);os.nice(5)
    try:run(args.job,args.model)
    except Exception:
        import traceback
        traceback.print_exc()
        path=args.job/'status.json';state=json.loads(path.read_text(encoding='utf-8'))
        state.update(state='error',message='Qwen 학습이 실패했습니다. 개인 서버의 학습 로그를 확인해 주세요. 기존 STT는 유지됩니다.')
        temp=path.with_suffix('.tmp');temp.write_text(json.dumps(state,ensure_ascii=False),encoding='utf-8');temp.replace(path)
        raise SystemExit(1)
