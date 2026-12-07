"""Check a completed notebook 07 or 08 without GPU or API calls."""

import argparse
import ast
import json
import re
import statistics
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from checks.dpo_v1 import export_judge, normalize, read_jsonl, sha256_bytes, validate_samples
from script.build_dpo_revision_notebook import FIRST_RUN, REVISION_PROMPT

JUDGE_FILES = {'judge_requests.jsonl', 'judge_system_prompt.md',
               'judge_response_schema.json', 'judge_run_config.json'}
DATA = ROOT / 'data/dpo_v1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def code_cells(notebook):
    return [cell for cell in notebook['cells'] if cell['cell_type'] == 'code']


def syntax(cell):
    return ast.dump(ast.parse(''.join(cell['source'])))


def verify(result_zip, judge_zip, executed_notebook, output):
    manifest = json.loads((DATA / 'manifest.json').read_text())
    protocol = json.loads((DATA / 'protocol.json').read_text())
    for relative, expected in manifest['source_hashes'].items():
        require(sha256_bytes((ROOT / relative).read_bytes()) == expected,
                'Frozen input has changed: ' + relative)
    questions = [q for q in read_jsonl(DATA / 'questions.jsonl') if q['pilot']]
    run = result_zip.stem
    revised = run.startswith('dpo_revision_pilot_')
    if revised:
        prepared = (ROOT / 'notebooks/08_dpo_preference_revision.ipynb').read_bytes()
        protocol.update(samples_per_question=1, seed_base=protocol['seed_base'] + 100000)
    else:
        prepared = (ROOT / 'notebooks/07_dpo_preference_pilot.ipynb').read_bytes()
        require(sha256_bytes(prepared) == manifest['notebook_sha256'], 'Notebook 07 has changed')
    expected_count = len(questions) * protocol['samples_per_question']
    cells = code_cells(json.loads(executed_notebook.read_bytes()))
    require(len(cells) == 4 and [syntax(c) for c in cells] == [syntax(c) for c in code_cells(json.loads(prepared))],
            'Executed code differs')
    require(all(c.get('execution_count') is not None and
                all(o['output_type'] != 'error' for o in c.get('outputs', [])) for c in cells),
            'Notebook records incomplete or failed execution')
    stdout = '\n'.join(''.join(o.get('text', [])) for c in cells for o in c['outputs']
                       if o['output_type'] == 'stream')
    input_judge = judge_zip.read_bytes()
    with zipfile.ZipFile(result_zip) as archive:
        require(re.fullmatch(r'dpo_(pref|revision)_pilot_\d{8}T\d{12}', run), 'Unexpected run archive name')
        names = {'samples.jsonl', 'questions.jsonl', 'run_metadata.json',
                 'judge/private_mapping.jsonl', f'{run}_for_judge.zip'}
        names.update('judge/' + name for name in JUDGE_FILES)
        if revised:
            names.update({'drafts.jsonl', 'revision_template.txt'})
        require(sorted(archive.namelist()) == sorted(f'{run}/{name}' for name in names),
                'Unexpected or duplicate members in result ZIP')
        require(all(info.file_size < 10_000_000 for info in archive.infolist()), 'Oversized run file')
        files = {name: archive.read(f'{run}/{name}') for name in names}
    meta = json.loads(files['run_metadata.json'])
    require(meta['run_id'] == run and run in stdout and f'{expected_count}/{expected_count}' in stdout,
            'Run ID or completion absent from notebook')
    require(meta['protocol'] == protocol and meta['source_hashes'] == manifest['source_hashes'], 'Run inputs differ')
    require('T4' in meta['gpu'] and meta['lora_layers'] == 252 and meta['effective_alpha_over_rank'] == .5,
            'GPU or scaling metadata differs')
    require(meta['samples'] == expected_count and meta['status'] == 'complete_awaiting_preferences', 'Run is incomplete')
    require([json.loads(line) for line in files['questions.jsonl'].splitlines()] == questions,
            'Question snapshot differs')
    rows = [json.loads(line) for line in files['samples.jsonl'].splitlines()]
    indexed = validate_samples(rows, questions, protocol, complete=True)
    for question in questions:
        variants = [indexed[question['id'], i] for i in range(protocol['samples_per_question'])]
        require(bool(variants[0]['input_token_ids']) and
                all(v['input_token_ids'] == variants[0]['input_token_ids'] for v in variants),
                'Generation prompts differ among variants: ' + question['id'])
    if revised:
        original = ROOT / 'results/dpo_v1' / FIRST_RUN
        first_samples = original / 'samples.jsonl'
        original_receipt = json.loads((original / 'verification.json').read_text())
        expected_recipe = {'recipe': 'sft_self_revision_v1', 'original_run': FIRST_RUN,
                           'original_draft_index': 0, 'original_samples_sha256': sha256_bytes(first_samples.read_bytes()),
                           'original_archive_sha256': original_receipt['input_sha256'][FIRST_RUN + '.zip']}
        require(meta['recipe'] == expected_recipe, 'Revision provenance differs')
        require(files['revision_template.txt'].decode() == REVISION_PROMPT, 'Revision instruction differs')
        drafts = {r['question_id']: r for r in read_jsonl(first_samples) if r['sample_index'] == 0}
        expected_drafts = [{'question_id': qid, 'answer': r['answer'], 'sample_index': 0}
                           for qid, r in drafts.items()]
        require([json.loads(line) for line in files['drafts.jsonl'].splitlines()] == expected_drafts,
                'Revised drafts differ from first samples')
    require(input_judge == files[f'{run}_for_judge.zip'], 'Standalone judge ZIP differs from embedded archive')
    sources = {}
    for name in ('data/development_v3/sources.json', 'data/sft_v3/corpus_v1/sources.json'):
        registry = json.loads((ROOT / name).read_text())['sources']
        for key, value in registry.items():
            sources.setdefault(key, {field: value[field] for field in ('title', 'url', 'supports', 'limits')})
    with tempfile.TemporaryDirectory() as temporary:
        judge = Path(temporary) / 'judge'
        export_judge(judge, run, questions, rows, sources, protocol,
                     (ROOT / 'judge/judge_prompt_v3.md').read_text(),
                     json.loads((ROOT / 'judge/judge_response_schema_v3.json').read_text()))
        require((judge / 'private_mapping.jsonl').read_bytes() == files['judge/private_mapping.jsonl'],
                'Judge request mapping differs from regenerated mapping')
        with zipfile.ZipFile(judge_zip) as archive:
            require(sorted(archive.namelist()) == sorted(JUDGE_FILES), 'Unexpected judge ZIP members')
            for name in JUDGE_FILES:
                require(archive.read(name) == files['judge/' + name] == (judge / name).read_bytes(),
                        'Judge input differs: ' + name)
    tokens = [r['generated_tokens'] for r in rows]
    summary = {
        'status': 'verified_generation_awaiting_judge', 'run_id': run, 'questions': len(questions),
        'samples': len(rows), 'judge_requests': len(rows), 'new_judge_scores': 0,
        'gpu': meta['gpu'], 'code_cells_verified': len(cells), 'frozen_sources_verified': len(manifest['source_hashes']),
        'completed_eos': sum(r['finish_reason'] == 'eos' for r in rows),
        'length_stops': sum(r['finish_reason'] == 'length' for r in rows),
        'empty_answers': sum(not r['answer'].strip() for r in rows),
        'median_tokens': statistics.median(tokens), 'min_tokens': min(tokens), 'max_tokens': max(tokens),
        'generation_minutes': sum(r['elapsed_seconds'] for r in rows) / 60,
        'peak_generation_gib': max(r['peak_allocated_gib'] for r in rows),
        'questions_with_duplicates': [q['id'] for q in questions
            if len({normalize(r['answer']) for r in rows if r['question_id'] == q['id']})
            < protocol['samples_per_question']],
        'input_sha256': {p.name: sha256_bytes(p.read_bytes()) for p in (result_zip, judge_zip, executed_notebook)},
    }
    if revised:
        summary.update({
            'drafts_verified_against': FIRST_RUN,
            'draft_0_median_tokens': statistics.median(r['generated_tokens'] for r in drafts.values()),
            'revisions_longer_than_draft': sum(r['generated_tokens'] > drafts[r['question_id']]['generated_tokens']
                                               for r in rows),
            'length_stop_question_ids': [r['question_id'] for r in rows if r['finish_reason'] == 'length'],
        })
    for name, content in files.items():
        if name == f'{run}_for_judge.zip':
            name = 'judge/for_judge.zip'
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    (output / 'verification.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n',
                                              encoding='utf-8')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result_zip', type=Path)
    parser.add_argument('--judge-zip', required=True, type=Path)
    parser.add_argument('--executed-notebook', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.result_zip, args.judge_zip, args.executed_notebook, args.output),
                     ensure_ascii=False, indent=2))
