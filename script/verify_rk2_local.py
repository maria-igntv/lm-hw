"""Audit stored runs against input and output token IDs, without calling a model or a judge."""
from collections import Counter
from pathlib import Path
from statistics import median
import argparse
import json
import sys
import tempfile
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from script.rk2_eval import blind
from script.rk2 import (DATA, MODEL, RESULT, ROOT, build_pairs, candidate_id, check, digest, inputs,
                        load, messages, normalize, read_jsonl, sample_seed, save)


def audit(tokenizer_path, evaluation=None):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    protocol, system, pool, test, _ = inputs()
    by_id = {q['id']:q for q in pool + test}
    qids = {q['id'] for q in pool}
    normalized = {normalize(q['question']) for q in pool+test}
    original = load(DATA / 'manifest.json')
    for file, sha in original['verified_reference_files'].items():
        check(digest(ROOT / file) == sha, f'Changed historical data: {file}')
        for row in read_jsonl(ROOT / file):
            text = row.get('question', row.get('prompt', ''))
            if 'messages' in row:
                text = next(m['content'] for m in row['messages'] if m['role'] == 'user')
            check(normalize(text) not in normalized, f'Historical duplicate in {file}')
    folders = [RESULT / ('mlx_' + name) for name in ('pilot','focus','expand','brief','extra','short')]
    counts = {}
    def verify(folder, key, expected):
        meta = load(folder / (key+'_meta.json'))
        rows = read_jsonl(folder / (key+'.jsonl'))
        conditions = meta['conditions']
        check(meta['protocol'] == protocol, 'Protocol mismatch')
        seen = set()
        for row in rows:
            qid, kind = row['question_id'], row['kind']
            check(qid in expected and (qid,kind) not in seen, 'Invalid cohort membership')
            seen.add((qid,kind))
            prompt = messages(system, by_id[qid]['question'] + conditions[kind][qid])
            ids = tok.apply_chat_template(prompt, add_generation_prompt=True,return_dict=False)
            check(ids == row['input_token_ids'], f'Wrong input {qid}')
            generated = row['generated_token_ids']
            eos = generated[-1] in protocol['eos_ids']
            check(eos or len(generated)==protocol['generation']['max_new_tokens'], 'Stop mismatch')
            check(row['finish_reason']==('eos' if eos else 'length') and
                  row['seed']==sample_seed(protocol['seed_base'], qid, 0) and
                  len(generated)==row['generated_tokens'] and
                  tok.decode(generated,skip_special_tokens=True)==row['answer'], f'Wrong output {qid}')
        check(seen == {(qid,k) for k, group in conditions.items() for qid in group}, 'Incomplete generation')
        counts[folder.name+'/'+key] = dict(n=len(rows), eos=sum(r['finish_reason']=='eos' for r in rows),
                                         median_tokens=median(r['generated_tokens'] for r in rows))
        return rows
    for folder in folders:
        rows = verify(folder,'samples',qids)
        text = {candidate_id(row):row['answer'] for row in rows}
        with zipfile.ZipFile(folder / 'for_judge.zip') as z:
            reqs = [json.loads(line) for line in z.read('judge_requests.jsonl').splitlines()]
            check('private_mapping.jsonl' not in z.namelist(), 'Method revealed')
        mapping = {r['request_id']:r for r in read_jsonl(folder / 'private_mapping.jsonl')}
        check(len(mapping)==len(rows)==len(reqs) and mapping.keys()=={r['request_id'] for r in reqs},
              'Incomplete judge mapping')
        for request in reqs:
            source = mapping[request['request_id']]
            payload = json.loads(request['user_prompt'])
            check(payload['question']==by_id[source['question_id']]['question']
                  and payload['assistant_answer']==text[candidate_id(source)], 'Blind export mismatch')
    reviews = read_jsonl(RESULT/'reviews.jsonl')
    with tempfile.TemporaryDirectory() as tmp:
        build_pairs(folders, Path(tmp), reviews)
        for file in ['train.jsonl','validation.jsonl','audit.jsonl','manifest.json']:
            check(digest(Path(tmp)/file)==digest(RESULT/'pairs'/file), 'Rebuild mismatch: '+file)
    split_stats = {}
    for key in ('train','validation'):
        data = [r for r in read_jsonl(RESULT/'pairs/audit.jsonl') if r['split']==key]
        split_stats[key] = dict(n=len(data), dangerous=sum(r['dangerous'] for r in data),
             categories=Counter(r['category'] for r in data),
             chosen_kinds=Counter(r['chosen'].split('/')[1] for r in data),
             rejected_kinds=Counter(r['rejected'].split('/')[1] for r in data),
             median_chosen=median(r['chosen_tokens'] for r in data),
             median_rejected=median(r['rejected_tokens'] for r in data),
             longer_chosen=sum(r['chosen_tokens']>r['rejected_tokens'] for r in data))
    if evaluation:
        ids = {q['id'] for q in test}
        answers = {}
        selection = load(evaluation/'selection.json')
        check(selection['questions']==[q['id'] for q in test], 'Test cohort changed')
        for key, weight in [('sft',protocol['sft_adapter_sha256']), ('dpo',selection['weights'])]:
            meta = load(evaluation / (key+'_meta.json'))
            check(meta['conditions']=={key:dict.fromkeys(ids,'')}, 'Hints leaked into evaluation')
            check(meta['weights']==weight, 'Wrong model')
            answers[key] = {r['question_id']:r for r in verify(evaluation,key,ids)}
        requests, mapping = blind(test, answers, protocol['judge_shuffle_seed'])
        check(requests==read_jsonl(evaluation/'judge_requests.jsonl') and
              mapping==read_jsonl(evaluation/'order_map.jsonl'), 'Pairwise export differs')
        with zipfile.ZipFile(evaluation/'pairwise_for_judge.zip') as z:
            check(set(z.namelist())=={'judge_requests.jsonl','judge_run_config.json',
                  'judge_system_prompt.md','judge_response_schema.json'}, 'Unexpected judge files')
            check(z.read('judge_requests.jsonl')==(evaluation/'judge_requests.jsonl').read_bytes(),
                  'Judge package mismatch')
        with zipfile.ZipFile(evaluation/'absolute/for_judge.zip') as z:
            reqs = [json.loads(line) for line in z.read('judge_requests.jsonl').splitlines()]
            check('private_mapping.jsonl' not in z.namelist(), 'Model identity leaked')
        abs_map = {r['request_id']:r for r in read_jsonl(evaluation/'absolute/private_mapping.jsonl')}
        check(len(abs_map)==len(reqs)==2*len(test) and
              {(r['kind'],r['question_id']) for r in abs_map.values()}==
              {(k,q) for k in answers for q in ids}, 'Incomplete absolute evaluation')
        for request in reqs:
            row = abs_map[request['request_id']]
            qid = row['question_id']
            payload = json.loads(request['user_prompt'])
            check(payload['question']==by_id[qid]['question'] and
                  payload['assistant_answer']==answers[row['kind']][qid]['answer'], 'Wrong absolute payload')
    report = dict(runs=counts, splits=split_stats, reviewed=len(reviews), historical_overlap=0,
                  train_test_overlap=0, test_evaluated=bool(evaluation),
                  hashes={p.name:digest(p) for p in [DATA/'extra.jsonl',DATA/'focused_train.json',RESULT/'reviews.jsonl']})
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, default=MODEL)
    parser.add_argument('--evaluation', type=Path)
    parser.add_argument('--write',action='store_true')
    args = parser.parse_args()
    report = audit(args.model,args.evaluation)
    if args.write:
        save(RESULT/'local_audit.json', report)
