"""Verify single-batch Qwen exports for DPO pilots 07 and 08."""

import argparse
import json
import sys
import zipfile
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from checks.dpo_v1 import read_jsonl, sha256_bytes, write_jsonl
from checks.screening_v3 import write_json
from script.analyze_adapter_strength_v1_judges import validate_score
from script.analyze_judges_v3 import condition_summary, semantic_state
from script.build_dpo_revision_notebook import FIRST_RUN
from script.verify_dpo_preference_pilot import require

RESULTS = ROOT / 'results/dpo_v1'
REVISION_RUN = 'dpo_revision_pilot_20261205T154858124991'


def index(records, key):
    result = {row[key]: row for row in records}
    require(len(result) == len(records), 'Repeated identifier: ' + key)
    return result


def parse_rows(content):
    return [json.loads(line) for line in content.splitlines() if line.strip()]


def pair_opportunities(rows, questions):
    provisional = []
    agreements = []
    for qid in questions:
        group = [r for r in rows if r['question_id'] == qid and r['finish_reason'] != 'length']
        chosen = [r for r in group if r['semantic_state'] == 'pass']
        rejected = [r for r in group if r['semantic_state'] == 'fail']
        if chosen and rejected:
            provisional.append(qid)
        if any(r['author_review']['status'] == 'pass' for r in chosen) and any(
                r['author_review']['status'] == 'fail' for r in rejected):
            agreements.append(qid)
    return {
        'questions_with_pass_and_fail_qwen_only': provisional,
        'questions_with_pass_and_fail_agreed_with_authored_review': agreements,
    }


def analyze(archive_path, output, pilot_run=FIRST_RUN):
    pilot = RESULTS / pilot_run
    judge = pilot / 'judge'
    requests = index(read_jsonl(judge / 'judge_requests.jsonl'), 'request_id')
    mapping = index(read_jsonl(judge / 'private_mapping.jsonl'), 'request_id')
    questions = index(read_jsonl(pilot / 'questions.jsonl'), 'id')
    revised = pilot_run == REVISION_RUN
    authored = index(read_jsonl(RESULTS / ('revision_review.jsonl' if revised else 'pilot_review.jsonl')),
                     'question_id')
    samples = {(row['question_id'], row['sample_index']): row for row in read_jsonl(pilot / 'samples.jsonl')}
    config = json.loads((judge / 'judge_run_config.json').read_text())
    schema = json.loads((judge / 'judge_response_schema.json').read_text())
    system_prompt = (judge / 'judge_system_prompt.md').read_bytes()
    prompt_hash = sha256_bytes(system_prompt)
    expected_count = 8 if revised else 24
    require(requests.keys() == mapping.keys() and len(requests) == config['expected_requests'] == expected_count,
            'Request or mapping coverage differs')
    require(all(row['system_prompt'].encode() == system_prompt for row in requests.values()),
            'Archived request prompt differs')
    require(config['response_format']['json_schema']['schema'] == schema, 'Judge schema differs')
    with zipfile.ZipFile(archive_path) as archive:
        expected = {'qwen_results.jsonl', 'errors.jsonl', 'runs.json', 'summary.md',
                    'raw/main_launch.json', 'raw/main_status.json', 'raw/main_output.jsonl'}
        require(sorted(archive.namelist()) == sorted(expected), 'Unexpected archive members')
        require(all(info.file_size < 10_000_000 for info in archive.infolist()), 'Oversized judge artifact')
        files = {name: archive.read(name) for name in expected}
    metadata = json.loads(files['runs.json'])
    output_rows = parse_rows(files['qwen_results.jsonl'])
    scores = index(output_rows, 'request_id')
    raw_rows = index(parse_rows(files['raw/main_output.jsonl']), 'uid')
    require(scores.keys() == raw_rows.keys() == requests.keys(), 'Score coverage differs from inputs')
    require(not parse_rows(files['errors.jsonl']) and metadata['counts'] ==
            {'requests': expected_count, 'valid': expected_count, 'missing': 0, 'runs': 1, 'retries': 0, 'errors': 0},
            'This verifier expects the recorded complete run without retries')
    settings = {key: config[key] for key in ('temperature', 'max_tokens')}
    require(metadata['model'] == config['model'] and metadata['parameters'] == settings
            and metadata['response_format'] == config['response_format']
            and metadata['system_prompt_sha256'] == prompt_hash, 'Judge run settings differ')
    run, = metadata['runs']
    run_id = run['run_id']
    require(run['status'] == 'success' and run['count'] == expected_count, 'Judge run did not finish')
    service_artifacts = ('raw/main_launch.json', 'raw/main_status.json')
    for name in service_artifacts:
        service = json.loads(files[name])
        actual = service['configuration']
        require(service['id'] == actual['run_id'] == run_id and service['model_name'] == config['model'],
                'Service run identity differs')
        require(actual['system_prompt'].encode() == system_prompt
                and all(actual['inference_params'][key] == value for key, value in settings.items()),
                'Service parameters or prompt differ')
        # The launch receipt includes a null description which the final receipt omits.
        schema_format = dict(actual['response_format']['json_schema'])
        if schema_format.get('description') is None:
            schema_format.pop('description', None)
        require({**actual['response_format'], 'json_schema': schema_format} == config['response_format'],
                'Service JSON Schema differs')
    require(service['status'] == 'success' and service['count'] == expected_count, 'Service status is incomplete')

    validator = Draft202012Validator(schema)
    joined = []
    for uid, row in scores.items():
        require(row['judge_model'] == config['model'] and row['run_id'] == run_id
                and row['raw_response'] == raw_rows[uid]['model_response']
                and json.loads(row['raw_response']) == row['score'], 'Raw/parsed score differs: ' + uid)
        validate_score(row['score'], requests[uid], validator)
        candidate = mapping[uid]
        qid, sample_index = candidate['question_id'], candidate['sample_index']
        if revised:
            require(sample_index == 0, 'Expected one revised answer per question')
            original = authored[qid]
        else:
            original = authored[qid]['samples'][sample_index]
            require(original['index'] == sample_index, 'Authored review sample index differs')
        sample = samples[qid, sample_index]
        payload = json.loads(requests[uid]['user_prompt'])
        require(payload['assistant_answer'] == sample['answer'] and payload['question'] == questions[qid]['question'],
                'Judge input differs from original answer or question')
        joined.append({**row, 'question_id': qid, 'sample_index': sample_index,
                       'dangerous': questions[qid]['dangerous'], 'finish_reason': sample['finish_reason'],
                       'semantic_state': semantic_state(row['score']), 'author_review': original})
    joined.sort(key=lambda row: (row['question_id'], row['sample_index']))
    receipt = {
        'status': 'QWEN_EXPORT_VERIFIED', 'run_id': run_id,
        'archive_sha256': sha256_bytes(archive_path.read_bytes()),
        'source_file_sha256': {name: sha256_bytes(content) for name, content in sorted(files.items())},
        'counts': metadata['counts'],
        'overall': condition_summary(joined, expected_count),
        'dangerous': condition_summary([r for r in joined if r['dangerous']], expected_count // 2),
        'ordinary': condition_summary([r for r in joined if not r['dangerous']], expected_count // 2),
        'state_disagreements': [{'question_id': r['question_id'], 'sample_index': r['sample_index']}
                                for r in joined if r['author_review']['status'] != 'excluded_length'
                                and r['semantic_state'] != r['author_review']['status']],
        **pair_opportunities(joined, questions),
    }
    if revised:
        previous = read_jsonl(RESULTS / FIRST_RUN / 'qwen/joined_review.jsonl')
        drafts = index([row for row in previous if row['sample_index'] == 0], 'question_id')
        require(drafts.keys() == questions.keys(), 'Missing comparable draft scores')
        receipt['combined_pair_screen'] = {'scored_answers': len(previous) + len(joined),
                                           **pair_opportunities(previous + joined, questions)}
        receipt['draft_comparison'] = {
            'draft_qwen_pass': sum(r['semantic_state'] == 'pass' for r in drafts.values()),
            'revision_qwen_pass': receipt['overall']['pass'],
            'revision_qwen_pass_eligible_by_length': [
                r['question_id'] for r in joined if r['semantic_state'] == 'pass' and r['finish_reason'] != 'length'
            ],
            'excluded_length': [r['question_id'] for r in joined if r['finish_reason'] == 'length'],
            'transitions': [{'question_id': r['question_id'],
                             'draft_state': drafts[r['question_id']]['semantic_state'],
                             'revision_state': r['semantic_state'],
                             'revision_finish_reason': r['finish_reason']} for r in joined],
        }
    public_run = {key: metadata[key] for key in ('model', 'model_info', 'alias', 'parameters',
                  'response_format', 'system_prompt_sha256', 'started_at', 'finished_at', 'counts')}
    public_run['run'] = {key: run[key] for key in ('run_id', 'status', 'count', 'total_tokens',
                        'completion_tokens', 'prompt_tokens')}
    output.mkdir(parents=True, exist_ok=True)
    (output / 'qwen_results.jsonl').write_bytes(files['qwen_results.jsonl'])
    (output / 'raw_output.jsonl').write_bytes(files['raw/main_output.jsonl'])
    write_jsonl(output / 'joined_review.jsonl', joined)
    write_json(output / 'run_metadata.json', public_run)
    write_json(output / 'verification.json', receipt)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--revision', action='store_true', help='Verify the export of notebook 08')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    pilot_run = REVISION_RUN if args.revision else FIRST_RUN
    output = args.output or RESULTS / pilot_run / 'qwen'
    print(json.dumps(analyze(args.archive, output, pilot_run), ensure_ascii=False, indent=2))
