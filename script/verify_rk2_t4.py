"""Validate the archived Colab run offline. Never execute code from a submitted notebook."""
import argparse
import base64
from collections import Counter
from io import BytesIO
import json
import math
from pathlib import Path
import re
import sys
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from script.rk2 import RESULT, MODEL, check, digest, load, read_jsonl, save, inputs
from script.rk2_case_audit import summarize

TRAIN = RESULT / 't4_train'
EVAL = RESULT / 't4_eval'


def check_zip(path, folder):
    with ZipFile(path) as z:
        names = z.namelist()
        check(len(names) == len(set(names)), 'Duplicate archive entries')
        for name in names:
            dest = folder / name
            check(dest.resolve().is_relative_to(folder.resolve()), 'Unexpected archive path')
            if not name.endswith('/'):
                check(z.read(name) == dest.read_bytes(), 'Archive differs: '+name)


def verify_training():
    proto = inputs()[0]
    manifest = load(RESULT/'pairs/manifest.json')
    for name, sha in manifest['sha256'].items():
        check(digest(RESULT/'pairs'/(name+'.jsonl')) == sha, 'Pair file changed')
    for prefix, steps in [('smoke_',2),('',8)]:
        meta = load(TRAIN/(prefix+'metrics.json'))
        check(meta['device']=='cuda' and meta['precision']=='NF4/FP16' and
              meta['pairs']==manifest and meta['steps']==steps and
              meta['model']==proto['base_model'], 'Training configuration differs')
        check(meta['reference_unchanged'] and meta['reload_equal'] and
              meta['max_reference_delta'] < 1e-4 and abs(meta['initial_loss']-math.log(2)) < 1e-4,
              'Reference or reload check failed')
        logs = read_jsonl(TRAIN/(prefix+'history.jsonl'))
        rows = [r for r in logs if 'loss' in r]
        check([r['step'] for r in rows]==list(range(1, steps+1)), 'Missing optimizer logs')
        check(all(math.isfinite(v) for r in logs for v in r.values() if isinstance(v,float))
              and all(r['grad_norm']>0 for r in rows), 'Bad gradient or metrics')
        for r in rows:
            check(abs(r['rewards/chosen']-r['rewards/rejected']-r['rewards/margins']) < 1e-6,
                  'Margin mismatch')
    check(meta['validation_complete'] and meta['validation_before']==load(TRAIN/'validation_before.json')
          and all(logs[-1][k]==v for k,v in meta['validation_after'].items()), 'Validation differs')
    cfg = load(TRAIN/'adapter/adapter_config.json')
    check(cfg['base_model_name_or_path']==proto['base_model'] and cfg['revision']==proto['base_revision']
          and cfg['r']==16 and cfg['lora_alpha']==8, 'Wrong adapter config')
    sha = digest(TRAIN/'adapter/adapter_model.safetensors')
    check(sha == meta['weights_sha256'] == load(EVAL/'selection.json')['weights']
          == load(EVAL/'dpo_meta.json')['weights'], 'DPO checkpoint mismatch')
    check(sha != proto['sft_adapter_sha256']==load(EVAL/'sft_meta.json')['weights'], 'Wrong SFT')
    for key in ['sft','dpo']:
        run = load(EVAL/(key+'_meta.json'))
        check(all(run[k]==meta[k] for k in ('device','precision','torch','transformers','peft')),
              'Different runtime')
    return meta


def compare_tensors(sft):
    import numpy as np
    from safetensors import safe_open
    check(digest(sft)==inputs()[0]['sft_adapter_sha256'], 'Bad source weights')
    changed = total = 0
    with safe_open(sft, framework='numpy') as a, safe_open(
            TRAIN/'adapter/adapter_model.safetensors',framework='numpy') as b:
        check(a.keys()==b.keys() and len(b.keys())==504, 'Different LoRA structure')
        for key in a.keys():
            x, y = a.get_tensor(key), b.get_tensor(key)
            check(x.shape==y.shape and np.isfinite(y).all(), 'Invalid tensor: '+key)
            changed += int(not np.array_equal(x,y))
            total += y.size
    check(changed>0, 'No update')
    return dict(tensors=504, changed=changed, parameters=total, finite=True)


def verify_notebook(path, meta):
    cells = load(path)['cells']
    output = ''.join(''.join(o.get('text',[])) for c in cells for o in c.get('outputs',[]))
    check('Tesla T4' in output and 'Invalid update' in output and 'Пробный запуск пройден' in output,
          'Missing Colab diagnostics')
    check(all(str(meta['validation_'+k]['eval_loss']) in output for k in ['before','after']),
          'Different validation losses')
    source = '\n'.join(''.join(c['source']) for c in cells)
    check('scale=16.0' in source, 'Missing GradScaler correction')
    payloads = re.findall(r"b64decode\('([^']+)'", source)
    with ZipFile(BytesIO(base64.b64decode(payloads[1]))) as data:
        for name in ('manifest.json','train.jsonl','validation.jsonl','audit.jsonl'):
            check(data.read(name)==(RESULT/'pairs'/name).read_bytes(), 'Notebook pairs differ')
    plots = [base64.b64decode(o['data']['image/png']) for c in cells for o in c.get('outputs',[])
             if 'image/png' in o.get('data',{})]
    check((TRAIN/'training.png').read_bytes() in plots, 'Training plot differs')


def verify_review():
    first = {}
    for r in read_jsonl(EVAL/'judge_requests.jsonl'):
        first.setdefault(json.loads(r['user_prompt'])['question'],r['request_id'])
    votes = read_jsonl(EVAL/'author_votes.jsonl')
    check(len(first)==16 and list(first.values())==[v['request_id'] for v in votes],
          'Expected the first shuffled order per question')
    mapping = {r['request_id']:r for r in read_jsonl(EVAL/'order_map.jsonl')}
    check(summarize(EVAL)==load(EVAL/'author_rubric.json'), 'Recompute rubric')
    return dict(n=len(votes), dpo_position=Counter(mapping[v['request_id']]['dpo_position'] for v in votes),
                votes_sha256=digest(EVAL/'author_votes.jsonl'))


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--originals',type=Path,help='Directory with both ZIPs and the executed notebook')
    ap.add_argument('--sft',type=Path,default=MODEL.parent/'rk2-sft/adapter_model.safetensors')
    ap.add_argument('--write', action='store_true')
    args = ap.parse_args()
    meta = verify_training()
    report = dict(weights_sha256=meta['weights_sha256'], pairs=meta['pairs']['sha256'],
                  tensors=compare_tensors(args.sft),review=verify_review())
    if args.originals:
        paths = [args.originals/n for n in ('rk2_t4_training.zip','rk2_t4_evaluation.zip','RK2_T4 (1).ipynb')]
        check_zip(paths[0],TRAIN)
        check_zip(paths[1],EVAL)
        verify_notebook(paths[2],meta)
        report['source_sha256'] = {p.name:digest(p) for p in paths}
    print(json.dumps(report,indent=2))
    if args.write:
        check(args.originals is not None,'Originals required to update verification')
        save(RESULT/'t4_verification.json',report)
