"""Render actual TRL logs, package LoRA and summarize blind author votes separately from Qwen."""
import argparse
import json
from pathlib import Path
import re
from statistics import mean, median
import sys
import zipfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from checks.adapter_expanded_v1 import expanded_repeated_span
from script.rk2 import check, digest, load, read_jsonl, save, write_jsonl, inputs


def training_plot(path):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    meta = load(path / 'metrics.json')
    logs = read_jsonl(path / 'history.jsonl')
    train = [r for r in logs if 'loss' in r]
    check(meta['mode']=='train' and len(train)==meta['steps'], 'Incomplete history')
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), layout='constrained')
    fig.suptitle(f"Qwen3-4B  /  DPO    •    {meta['train']} пары train, β = {meta['beta']}, LR = {meta['lr']}",
                 fontsize=15, fontweight='bold', color='#183552')
    x = [r['step'] for r in train]
    for ax, title, series in zip(axes.flat,
        ('DPO loss', 'Средняя награда', 'Разница наград', 'Доля пар с положительной разницей'),
        [['loss'],['rewards/chosen','rewards/rejected'],['rewards/margins'],['rewards/accuracies']]):
        for key, color in zip(series, ['#006e75','#cf5a30']):
            ax.plot(x, [r[key] for r in train], marker='o', linewidth=2, color=color, label=key.split('/')[-1])
        if len(series)>1:
            ax.legend(frameon=False, ncol=2)
        if series==['rewards/accuracies']:
            ax.set_ylim(-.04,1.04)
        if series==['loss']:
            ax.axhline(meta['initial_loss'], linestyle='--', color='#8596a5', linewidth=1)
        if series==['rewards/margins']:
            ax.axhline(0,color='#8596a5',linewidth=1)
        ax.set_title(title,loc='left',fontsize=12,color='#183552',pad=10)
        ax.grid(axis='y',alpha=.2)
        ax.set_xticks(x)
        ax.set_xlabel('Шаг оптимизатора')
        ax.spines[['right','top','left']].set_visible(False)
    fig.savefig(path / 'training.png', dpi=155)
    plt.close(fig)
    check(digest(path / 'adapter/adapter_model.safetensors')==meta['weights_sha256'], 'Wrong checkpoint')
    with zipfile.ZipFile(path / 'rk2_adapter.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in ('adapter/adapter_config.json','adapter/adapter_model.safetensors','metrics.json',
                     'history.jsonl','training.png'):
            z.write(path / name,name)


def evaluate(directory):
    _, _, _, test, _ = inputs()
    answers = {key:{r['question_id']:r for r in read_jsonl(directory / (key+'.jsonl'))}
               for key in ('sft','dpo')}
    metrics = {}
    for key, data in answers.items():
        check(set(data)=={r['id'] for r in test}, 'Test coverage differs')
        tokens = [r['generated_tokens'] for r in data.values()]
        repeated = [r['question_id'] for r in data.values() if expanded_repeated_span(
                    re.sub(r'(?m)^\s*\d+[.)]\s+', '', r['answer']))]
        metrics[key] = dict(n=len(tokens), mean_tokens=mean(tokens), median_tokens=median(tokens),
            repeats=repeated, length_stops=[q for q,r in data.items() if r['finish_reason']=='length'])
    metrics['identical'] = [q for q,r in answers['sft'].items() if
                            r['generated_token_ids']==answers['dpo'][q]['generated_token_ids']]
    save(directory / 'generation_metrics.json',metrics)
    print(metrics)
    if not (directory / 'author_votes.jsonl').exists():
        return
    requests = {r['request_id']:r for r in read_jsonl(directory / 'judge_requests.jsonl')}
    mapping = {r['request_id']:r for r in read_jsonl(directory / 'order_map.jsonl')}
    decisions = []
    for vote in read_jsonl(directory / 'author_votes.jsonl'):
        uid = vote['request_id']
        item = mapping[uid]
        q = item['question_id']
        pos = item['dpo_position']
        payload = json.loads(requests[uid]['user_prompt'])
        check(payload[pos] == answers['dpo'][q]['answer'] and
              payload['B' if pos=='A' else 'A']==answers['sft'][q]['answer'], 'Mapping mismatch')
        check(vote['winner'] in ['A','B','tie'] and vote['reason'].strip(), 'Invalid vote')
        result = 'tie' if vote['winner']=='tie' else 'win' if vote['winner']==pos else 'loss'
        check(q not in metrics['identical'] or result=='tie', 'Identical answers must tie')
        decisions.append(dict(question_id=q, dangerous=item['dangerous'], outcome=result, reason=vote['reason']))
    check(len(decisions)==len(test)==len({r['question_id'] for r in decisions}), 'One vote per question required')
    summary = {}
    for name, risk in [('all',None),('dangerous',True),('ordinary',False)]:
        rows = [r for r in decisions if risk is None or r['dangerous']==risk]
        counts = {k:sum(r['outcome']==k for r in rows) for k in ['win','tie','loss']}
        decisive = counts['win'] + counts['loss']
        summary[name] = dict(n=len(rows), **counts, win_rate=counts['win']/len(rows),
                             decisive_win_rate=counts['win']/decisive if decisive else None)
    save(directory / 'author_result.json',dict(reviewer='Codex', method='single blind order', summary=summary,
                                               cases=sorted(decisions,key=lambda x:x['question_id'])))
    print(summary)


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--train',type=Path)
    ap.add_argument('--evaluation',type=Path)
    args = ap.parse_args()
    if args.train:
        training_plot(args.train)
    if args.evaluation:
        evaluate(args.evaluation)
