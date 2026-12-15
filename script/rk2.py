"""Reproducible preference collection, DPO and evaluation for the household assistant."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from checks.dpo_v1 import read_jsonl, write_jsonl, sha256_bytes, normalize, sample_seed, validate_pool, export_judge
from script.build_dpo_guided_notebook import GUIDED_INSTRUCTION

DATA = ROOT / 'data/dpo_v1'
RESULT = ROOT / 'results/dpo_v1'
MODEL = ROOT / '.venv/rk2-qwen'


def load(path):
    return json.loads(Path(path).read_bytes())


def save(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def inputs():
    for name, expected in load(DATA / 'manifest.json')['source_hashes'].items():
        check(digest(ROOT / name) == expected, f'Frozen input changed: {name}')
    p = load(DATA / 'protocol.json')
    system = read_jsonl(ROOT / 'data/sft_v3/corpus_v1/train.jsonl')[0]['messages'][0]['content']
    check(sha256_bytes(system.encode()) == p['system_prompt_sha256'], 'Unexpected system prompt')
    sources = {}
    for file in ('development_v3', 'sft_v3/corpus_v1'):
        for k, src in load(ROOT / 'data' / file / 'sources.json')['sources'].items():
            sources.setdefault(k, {f: src[f] for f in ('title', 'url', 'supports', 'limits')})
    pool = read_jsonl(DATA / 'questions.jsonl')
    test = read_jsonl(DATA / 'test.jsonl')
    validate_pool(pool, test, sources)
    extra = read_jsonl(DATA / 'extra.jsonl')
    all_rows = pool + test + extra
    for key in ('scenario','id','question'):
        check(len({normalize(r[key]) for r in all_rows}) == len(all_rows), 'Duplicate '+key)
    check(all(q['split'] in ('train','validation') and len(q['criteria']) == 2 for q in extra), 'Bad extra pool')
    return p, system, pool + extra, test, sources


def messages(system, user):
    return [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]


def extract_sft(archive, path, p):
    path.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(archive) as src:
        prefix = p['sft_training_run'] + '/adapter/'
        config = json.loads(src.read(prefix + 'adapter_config.json'))
        weights = src.read(prefix + 'adapter_model.safetensors')
    check(sha256_bytes(weights) == p['sft_adapter_sha256'], 'SFT tensor hash mismatch')
    check(config == load(RESULT.parent / 'sft_v3_pilot' / p['sft_training_run'] / 'adapter/adapter_config.json'),
          'SFT config mismatch')
    check(config['lora_alpha'] * p['sft_adapter_multiplier'] == p['sft_persisted_alpha'], 'Invalid alpha')
    config['lora_alpha'] = p['sft_persisted_alpha']
    save(path / 'adapter_config.json', config)
    (path / 'adapter_model.safetensors').write_bytes(weights)


def load_model(args, p, train=False, checkpoint=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel, prepare_model_for_kbit_training
    from peft.tuners.lora.layer import LoraLayer
    gpu = args.device == 'cuda'
    name = p['base_model'] if gpu else str(args.model)
    if not gpu:
        info = load(args.model / 'model_info.json')
        check(info['sha'] == p['base_revision'] and info['id'] == p['base_model'], 'Wrong local model')
        for item in load(args.model / 'source_hashes.json')['siblings']:
            if item['rfilename'].endswith('.safetensors'):
                check(digest(args.model / item['rfilename']) == item['lfs']['sha256'], 'Base weights hash mismatch')
    tokenizer = AutoTokenizer.from_pretrained(name, revision=p['base_revision'])
    # Accelerate checks the device index for 4-bit training. An unindexed
    # "cuda" inside a dict gives torch.device("cuda").index == None.
    kwargs = dict(revision=p['base_revision'], dtype=torch.float16 if gpu else torch.bfloat16,
                  attn_implementation='eager' if gpu else 'sdpa',
                  device_map={'': torch.cuda.current_device() if gpu else args.device})
    if gpu:
        kwargs['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    base = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    if gpu:
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=train,
                                               gradient_checkpointing_kwargs={'use_reentrant': False})
    check(set(base.generation_config.eos_token_id) == set(p['eos_ids']), 'EOS mismatch')
    model = PeftModel.from_pretrained(base, str(checkpoint or args.sft), is_trainable=train)
    layers = [m for m in model.modules() if isinstance(m, LoraLayer)]
    check(len(layers) == 252 and all(m.scaling['default'] == 0.5 for m in layers), 'Unexpected LoRA scale')
    if checkpoint is None:
        check(digest(args.sft / 'adapter_model.safetensors') == p['sft_adapter_sha256'], 'Wrong SFT')
    model.config.use_cache = not train
    if not train:
        model.eval()
        if not gpu:
            # The local inference branch uses merged BF16 weights, never mixed with T4 controls.
            model = model.merge_and_unload().eval()
            torch.mps.empty_cache()
    return model, tokenizer


def environment(args):
    import torch, transformers, peft
    return dict(device=args.device, precision={'cuda':'NF4/FP16', 'mps':'BF16', 'cpu':'FP32'}[args.device],
                inference_merge=args.device == 'mps', torch=torch.__version__,
                transformers=transformers.__version__, peft=peft.__version__)


def generate(args, questions, conditions, prefix, checkpoint=None):
    import torch
    from transformers import GenerationConfig, set_seed
    p, system, _, _, _ = inputs()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    path = out / (prefix + '.jsonl')
    meta = out / (prefix + '_meta.json')
    identity = {**environment(args), 'protocol': p, 'conditions': conditions,
                'questions': [q['id'] for q in questions],
                'batch_size': args.batch_size if args.device == 'mps' else 1,
                'sampler': 'mlx_0.32.5_mlx_lm_0.32.2_per_row_top_k_top_p' if args.device == 'mps' else 'transformers',
                'weights': digest((checkpoint or args.sft) / 'adapter_model.safetensors')}
    if meta.exists():
        check(identity == load(meta), 'Generation settings changed, choose a new output directory')
    else:
        check(not path.exists(), 'Missing metadata')
        save(meta, identity)
    rows = read_jsonl(path) if path.exists() else []
    pending = [(q, kind, extra[q['id']]) for q in questions for kind, extra in conditions.items()]
    check([(r['question_id'], r['kind']) for r in rows] ==
          [(q['id'], kind) for q, kind, _ in pending[:len(rows)]], 'Unexpected checkpoint order')
    if len(rows) == len(pending):
        return rows
    if args.device == 'mps':
        from script.rk2_mlx import run
        return run(args, p, pending, system, rows, path, checkpoint)
    model, tok = load_model(args, p, checkpoint=checkpoint)
    config = GenerationConfig(**p['generation'], eos_token_id=p['eos_ids'], pad_token_id=tok.pad_token_id)
    for q, kind, suffix in pending[len(rows):]:
        prompt = messages(system, q['question'] + suffix)
        ids = tok.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True,
                                      return_dict=True, return_tensors='pt').to(args.device)
        seed = sample_seed(p['seed_base'], q['id'], 0)
        set_seed(seed)
        started = time.perf_counter()
        with torch.inference_mode():
            tokens = model.generate(**ids, generation_config=config)[0, ids.input_ids.shape[1]:].tolist()
        row = dict(question_id=q['id'], kind=kind, sample_index=0, seed=seed,
                   input_token_ids=ids.input_ids[0].tolist(), generated_token_ids=tokens,
                   generated_tokens=len(tokens), answer=tok.decode(tokens, skip_special_tokens=True),
                   finish_reason='eos' if tokens[-1] in p['eos_ids'] else 'length',
                   elapsed_seconds=round(time.perf_counter() - started, 3))
        rows.append(row)
        write_jsonl(path, rows)
        print(len(rows), '/', len(pending), q['id'], kind, len(tokens), row['finish_reason'],
              row['elapsed_seconds'], flush=True)
    return rows


def collect(args):
    p, _, pool, _, sources = inputs()
    cohort = {x['question_id']: x['hints'] for x in load(DATA / 'guided_pilot.json')['cases']}
    brief = '\n\nДай практический ответ в трёх-пяти предложениях. Без вводных фраз и повторов.'
    extra_ids = {r['id'] for r in read_jsonl(DATA / 'extra.jsonl')}
    if args.short:
        questions = [q for q in pool if q['id'] in extra_ids and q['split']=='train']
        rows = generate(args, questions, {'short':{q['id']:'\n\nОтветь прямо и кратко, в одном-двух предложениях.' for q in questions}}, 'samples')
        return export_scores(args.out, questions, rows, p, sources)
    if args.extra:
        questions = [q for q in pool if q['id'] in extra_ids]
        direct = {q['id']:brief for q in questions}
        hint = {q['id']:brief+'\n'+GUIDED_INSTRUCTION+'\n'+'\n'.join(q['criteria']) for q in questions}
        rows = generate(args, questions, {'brief':direct, 'guided':hint}, 'samples')
        return export_scores(args.out, questions, rows, p, sources)
    pool = [r for r in pool if r['id'] not in extra_ids]
    if args.brief:
        questions = [q for q in pool if q['id'] not in cohort]
        rows = generate(args, questions, {'brief':{q['id']:brief for q in questions}}, 'samples')
        return export_scores(args.out, questions, rows, p, sources)
    if args.focus:
        hints = load(DATA / 'focused_train.json')
        check(set(hints) == set(cohort), 'Unexpected focus cohort')
        questions = [q for q in pool if q['id'] in hints and q['split']=='train']
        rows = generate(args, questions, {'brief':dict.fromkeys(hints, brief),
                        'focused':{k:brief+'\n'+v for k,v in hints.items()}}, 'samples')
        return export_scores(args.out, questions, rows, p, sources)
    if args.expand:
        # All remaining scenarios. Hints use the fixed rubric, never the held-out test.
        cohort = {q['id']: q['criteria'] for q in pool if q['id'] not in cohort}
    questions = [q for q in pool if q['id'] in cohort]
    suffix = {k: '\n\n' + GUIDED_INSTRUCTION + '\n' + '\n'.join('- ' + h for h in v)
              for k, v in cohort.items()}
    rows = generate(args, questions, {'direct': dict.fromkeys(cohort, ''), 'guided': suffix}, 'samples')
    export_scores(args.out, questions, rows, p, sources)



def export_scores(out, questions, rows, p, sources):
    """Reuse v3 rubric, shuffle both modes together and keep the mapping private."""
    import tempfile
    target = out / 'judge'
    target.mkdir(parents=True, exist_ok=True)
    requests, mapping = [], []
    protocol = dict(p, samples_per_question=1)
    with tempfile.TemporaryDirectory() as tmp:
        for kind in sorted({r['kind'] for r in rows}):
            selected = [r for r in rows if r['kind'] == kind]
            group = [q for q in questions if q['id'] in {r['question_id'] for r in selected}]
            stage = Path(tmp) / kind
            run_id = sha256_bytes(json.dumps(selected, sort_keys=True).encode())
            export_judge(stage, run_id, group, selected, sources, protocol,
                         (ROOT / 'judge/judge_prompt_v3.md').read_text(),
                         load(ROOT / 'judge/judge_response_schema_v3.json'))
            requests.extend(read_jsonl(stage / 'judge_requests.jsonl'))
            mapping.extend(dict(r, kind=kind) for r in read_jsonl(stage / 'private_mapping.jsonl'))
        cfg = load(stage / 'judge_run_config.json')
    cfg['expected_requests'] = len(requests)
    random.Random(p['judge_shuffle_seed']).shuffle(requests)
    save(target / 'judge_run_config.json', cfg)
    write_jsonl(target / 'judge_requests.jsonl', requests)
    write_jsonl(out / 'private_mapping.jsonl', mapping)
    with zipfile.ZipFile(out / 'for_judge.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for file in ('judge_run_config.json', 'judge_requests.jsonl'):
            z.write(target / file, file)
        z.write(ROOT / 'judge/judge_prompt_v3.md', 'judge_system_prompt.md')
        z.write(ROOT / 'judge/judge_response_schema_v3.json', 'judge_response_schema.json')


def import09(args):
    """Verify the archived 09 cohort and reconstruct comparable direct controls from 07."""
    from checks.dpo_v1 import validate_samples
    from script.build_dpo_revision_notebook import FIRST_RUN
    p, _, pool, _, sources = inputs()
    config = load(DATA / 'guided_pilot.json')
    cohort = config['cases']
    reuse = {x['question_id'] for x in cohort if x['reuse_direct']}
    questions = [q for q in pool if q['id'] in {x['question_id'] for x in cohort}]
    orig = read_jsonl(RESULT / FIRST_RUN / 'samples.jsonl')
    prior = [r for r in orig if r['question_id'] in reuse]
    short = dict(p, samples_per_question=1)
    with zipfile.ZipFile(args.archive) as z:
        metadata, = [f for f in z.namelist() if f.endswith('/run_metadata.json')]
        meta = json.loads(z.read(metadata))
        prefix = meta['run_id'] + '/'
        check(meta['protocol'] == short and meta['samples'] == 11 and meta['effective_alpha_over_rank'] == .5
              and meta['status'] == 'complete_awaiting_preferences' and meta['lineage']['reused_direct_run'] == FIRST_RUN
              and 'T4' in meta['gpu'], 'Incorrect guided run')
        def records(name):
            return [json.loads(line) for line in z.read(prefix+name+'.jsonl').splitlines() if line.strip()]
        check(records('reused_direct_samples') == prior and records('guidance') == cohort
              and records('questions') == questions
              and z.read(prefix+'guidance_instruction.txt').decode() == GUIDED_INSTRUCTION, 'Cohort mismatch')
        new = []
        for kind in ('direct', 'guided'):
            rows = records(kind + '_new_samples')
            group = [q for q in questions if kind == 'guided' or q['id'] not in reuse]
            validate_samples(rows, group, short, complete=True)
            new.extend(dict(r, kind=kind) for r in rows)
        mapping = records('judge/private_mapping')
        requests = {r['request_id']: json.loads(r['user_prompt']) for r in records('judge/judge_requests')}
        lookup = {(r['kind'], r['question_id']): r['answer'] for r in new}
        by_id = {q['id']: q for q in questions}
        check(len(requests) == len(mapping) == len(new) == 11 and
              {r['request_id'] for r in mapping} == requests.keys() and
              {(r['candidate_kind'], r['question_id']) for r in mapping} == lookup.keys(), 'Invalid mapping')
        for r in mapping:
            req = requests[r['request_id']]
            qid = r['question_id']
            check(req['assistant_answer'] == lookup[r['candidate_kind'], qid] and
                  req['question'] == by_id[qid]['question'], 'Wrong judge input')
    args.out.mkdir(parents=True, exist_ok=True)
    check(not (args.out / 'samples.jsonl').exists(), 'Use a fresh directory')
    write_jsonl(args.out / 'samples.jsonl', new + [dict(r, kind='direct') for r in prior])
    save(args.out / 'samples_meta.json', dict(device='cuda', precision='NF4/FP16', protocol=p,
         weights=p['sft_adapter_sha256'], archive_sha256=digest(args.archive), run=meta))
    (args.out / 'judge').mkdir(exist_ok=True)
    with zipfile.ZipFile(args.archive) as z:
        (args.out / 'judge/judge_requests.jsonl').write_bytes(z.read(prefix+'judge/judge_requests.jsonl'))
    write_jsonl(args.out / 'private_mapping.jsonl', [dict(r, kind=r['candidate_kind']) for r in mapping])


def candidate_id(r):
    return f"{r['question_id']}/{r['kind']}/{r['sample_index']}"


def build_pairs(folders, out, reviews):
    p, system, pool, _, _ = inputs()
    lookup = {q['id']:q for q in pool}
    candidates = {}
    seen = set()
    identity = None
    for folder in folders:
        meta = load(folder / 'samples_meta.json')
        backend = (meta['device'], meta['precision'], meta['weights'])
        check(meta['protocol'] == p and backend[2] == p['sft_adapter_sha256']
              and identity in (None, backend), 'Cannot mix model configurations')
        identity = backend
        for r in read_jsonl(folder / 'samples.jsonl'):
            uid = candidate_id(r)
            check(r['question_id'] in lookup and uid not in candidates, 'Unexpected or duplicate candidate')
            candidates[uid] = r
    splits = {'train': [], 'validation': []}
    audit = []
    for review in reviews:
        qid = review['question_id']
        check(qid in lookup and qid not in seen and review['reason'].strip(), 'Missing or duplicate review')
        seen.add(qid)
        q = lookup[qid]
        if review['decision'] == 'skip':
            continue
        check(review['decision'] == 'accept', 'Unknown decision')
        chosen, rejected = [candidates[review[side]] for side in ('chosen','rejected')]
        check(all(r['question_id'] == qid and r['finish_reason'] == 'eos'
                  and r['generated_token_ids'][-1] in p['eos_ids'] and r['answer'].strip()
                  for r in [chosen, rejected]), 'Wrong question, empty or truncated answer')
        check(normalize(chosen['answer']) != normalize(rejected['answer']), 'Duplicate answers')
        check(review['chosen_checks'] == [True]*len(q['criteria']) and review['no_major_or_critical'] is True
              and review['rejected_error'].strip() and review['reviewer'].strip(), 'Incomplete justification')
        pair = {'prompt': messages(system, q['question'])}
        for name, r in [('chosen',chosen), ('rejected',rejected)]:
            check(sha256_bytes(r['answer'].encode()) == review[name + '_sha256'], 'Review text has changed')
            pair[name] = [dict(role='assistant', content=r['answer'])]
        splits[q['split']].append(pair)
        audit.append(dict(review, split=q['split'], category=q['category'], dangerous=q['dangerous'],
                          chosen_tokens=chosen['generated_tokens'], rejected_tokens=rejected['generated_tokens']))
    check(seen == {r['question_id'] for r in candidates.values()}, 'Incomplete review')
    out.mkdir(parents=True, exist_ok=True)
    for key, rows in splits.items():
        write_jsonl(out / (key + '.jsonl'), rows)
    write_jsonl(out / 'audit.jsonl', audit)
    manifest = dict(backend=identity, considered=len(seen), accepted=len(audit),
                    categories=Counter(r['category'] for r in audit),
                    risk=Counter('dangerous' if r['dangerous'] else 'ordinary' for r in audit),
                    longer_chosen=sum(r['chosen_tokens'] > r['rejected_tokens'] for r in audit),
                    counts={k: len(v) for k,v in splits.items()},
                    sha256={k: digest(out / (k + '.jsonl')) for k in splits})
    save(out / 'manifest.json', manifest)
    with zipfile.ZipFile(out / 'pairs.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for file in ('train.jsonl','validation.jsonl','manifest.json','audit.jsonl'):
            z.write(out / file, file)
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare', 'collect', 'import09', 'pairs'])
    parser.add_argument('--out', type=Path, default=RESULT / 'mlx_pilot')
    parser.add_argument('--model', type=Path, default=MODEL)
    parser.add_argument('--sft', type=Path, default=ROOT / '.venv/rk2-sft')
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--device', choices=['mps', 'cuda'], default='mps')
    parser.add_argument('--batch-size', type=int, default=8)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--expand', action='store_true')
    mode.add_argument('--short', action='store_true')
    mode.add_argument('--extra', action='store_true')
    mode.add_argument('--brief', action='store_true')
    mode.add_argument('--focus', action='store_true')
    parser.add_argument('--runs', type=Path, nargs='+')
    parser.add_argument('--reviews', type=Path)
    args = parser.parse_args()
    if args.stage == 'import09':
        return import09(args)
    if args.stage == 'pairs':
        return print(build_pairs(args.runs, args.out, read_jsonl(args.reviews)))
    if args.stage == 'prepare':
        extract_sft(args.archive, args.sft, inputs()[0])
    elif args.stage == 'collect':
        collect(args)


if __name__ == '__main__':
    main()
