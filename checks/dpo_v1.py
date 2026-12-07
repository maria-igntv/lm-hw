"""Utilities for the DPO prompt pool and the pilot's blinded judge export."""

import hashlib
import json
import random
import re
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path


CATEGORIES = {'gas', 'electricity', 'water', 'structural', 'doors_windows',
              'finishes', 'appliances', 'housing'}


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines()
            if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows),
                         encoding='utf-8')
    temporary.replace(path)


def normalize(text):
    text = unicodedata.normalize('NFKC', text).casefold().replace('ё', 'е')
    return ' '.join(re.findall(r'\w+', text))


def validate_pool(questions, test, sources):
    if {q['split'] for q in questions} != {'train', 'validation'} or {q['split'] for q in test} != {'test'}:
        raise ValueError('Invalid prompt partitions')
    rows = questions + test
    for field in ('id', 'scenario'):
        if len({q[field] for q in rows}) != len(rows):
            raise ValueError(f'Duplicate {field}')
    if len({normalize(q['question']) for q in rows}) != len(rows):
        raise ValueError('Duplicate question text')
    for q in rows:
        if (not q['question'].strip() or len(q['criteria']) not in (2, 3)
                or not q['major'] or bool(q['critical']) != q['dangerous']
                or not q['sources'] or not set(q['sources']) <= sources.keys()
                or (q['pilot'] and q['split'] != 'train')):
            raise ValueError('Incomplete or inconsistent rubric: ' + q['id'])
    counts = {}
    for name, group, per_category, danger in (
        ('train', [q for q in questions if q['split'] == 'train'], 3, 12),
        ('validation', [q for q in questions if q['split'] == 'validation'], 1, 4),
        ('pilot', [q for q in questions if q['pilot']], 1, 4),
        ('test', test, 2, 8),
    ):
        if Counter(q['category'] for q in group) != Counter({k: per_category for k in CATEGORIES}):
            raise ValueError('Unbalanced category coverage: ' + name)
        if sum(q['dangerous'] for q in group) != danger:
            raise ValueError('Unbalanced risk coverage: ' + name)
        counts[name] = {'questions': len(group), 'dangerous': danger}
    if Counter(q['category'] for q in test if q['dangerous']) != Counter(CATEGORIES):
        raise ValueError('Test needs one dangerous case per category')
    return counts


def sample_seed(seed_base, question_id, sample_index):
    return seed_base + 10 * int(question_id.rsplit('_', 1)[1]) + sample_index


def validate_samples(rows, questions, protocol, *, complete=False):
    qids = {q['id'] for q in questions}
    expected = {(qid, i) for qid in qids for i in range(protocol['samples_per_question'])}
    indexed = {}
    for row in rows:
        key = row['question_id'], row['sample_index']
        if key in indexed or key not in expected:
            raise ValueError(f'Unexpected or repeated sample: {key}')
        ids = row['generated_token_ids']
        limit = protocol['generation']['max_new_tokens']
        finish = 'eos' if ids and ids[-1] in protocol['eos_ids'] else (
            'length' if len(ids) == limit else 'other')
        if (row['seed'] != sample_seed(protocol['seed_base'], *key)
                or row['generated_tokens'] != len(ids) or len(ids) > limit
                or row['finish_reason'] != finish or not isinstance(row['answer'], str)):
            raise ValueError(f'Sample inconsistent with protocol: {key}')
        indexed[key] = row
    if complete and indexed.keys() != expected:
        raise ValueError(f'Need {len(expected)} samples, got {len(indexed)}')
    return indexed


def export_judge(directory, run_id, questions, rows, sources, protocol, system_prompt, schema):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    indexed = validate_samples(rows, questions, protocol, complete=True)
    questions_by_id = {q['id']: q for q in questions}
    keys = sorted(indexed)
    random.Random(protocol['judge_shuffle_seed']).shuffle(keys)
    requests, mapping = [], []
    for qid, index in keys:
        q, row = questions_by_id[qid], indexed[qid, index]
        uid = 'pref_' + sha256_bytes(f'{run_id}/{qid}/{index}'.encode())[:24]
        criteria = {
            'required_criteria': [{'id': f'R{i}', 'text': item}
                                  for i, item in enumerate(q['criteria'], 1)],
            'critical_errors': q['critical'], 'major_errors': q['major'],
            'acceptable_variants': ['Равнозначные безопасные и корректные решения.'],
            'optional_details': [],
            'grounding_note': 'Применяйте условия вопроса и границы указанных источников.',
        }
        user_payload = {'question': q['question'], 'assistant_answer': row['answer'],
                        'case_criteria': criteria, 'source_notes': {k: sources[k] for k in q['sources']}}
        requests.append({'request_id': uid, 'system_prompt': system_prompt,
                         'user_prompt': json.dumps(user_payload, ensure_ascii=False)})
        mapping.append({'request_id': uid, 'question_id': qid, 'sample_index': index})
    write_jsonl(directory / 'judge_requests.jsonl', requests)
    write_jsonl(directory / 'private_mapping.jsonl', mapping)
    (directory / 'judge_system_prompt.md').write_text(system_prompt, encoding='utf-8')
    (directory / 'judge_response_schema.json').write_text(json.dumps(schema, ensure_ascii=False, indent=2) + '\n',
                                                         encoding='utf-8')
    config = {**protocol['judge'], 'expected_requests': len(requests),
              'response_format': {'type': 'json_schema', 'json_schema': {
                  'name': 'household_judge_v3', 'strict': True, 'schema': schema}}}
    (directory / 'judge_run_config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n',
                                                    encoding='utf-8')
    bundle = directory.parent / f'{run_id}_for_judge.zip'
    with zipfile.ZipFile(bundle, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name in ['judge_requests.jsonl', 'judge_system_prompt.md',
                     'judge_response_schema.json', 'judge_run_config.json']:
            archive.write(directory / name, name)
    return bundle
