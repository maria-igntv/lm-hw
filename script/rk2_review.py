"""Validate blinded Qwen exports and join them to candidates without changing author reviews."""
import argparse
import json
from pathlib import Path
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jsonschema import Draft202012Validator
from script.analyze_adapter_strength_v1_judges import validate_score
from script.analyze_judges_v3 import semantic_state
from script.rk2 import (candidate_id, check, load, inputs, read_jsonl, write_jsonl, save,
                        ROOT, RESULT, sha256_bytes)


def join(folder, archive):
    p, _, pool, test, _ = inputs()
    questions = {q['id']:q for q in pool+test}
    requests = {r['request_id']:r for r in read_jsonl(folder / 'judge/judge_requests.jsonl')}
    mapping = read_jsonl(folder / 'private_mapping.jsonl')
    schema = Draft202012Validator(load(ROOT / 'judge/judge_response_schema_v3.json'))
    with zipfile.ZipFile(archive) as z:
        scores = [json.loads(x) for x in z.read('qwen_results.jsonl').splitlines() if x.strip()]
    by_id = {r['request_id']:r for r in scores}
    check(len(by_id) == len(scores) == len(mapping) and
          by_id.keys() == requests.keys() == {r['request_id'] for r in mapping}, 'Score coverage differs')
    result = []
    for item in mapping:
        uid = item['request_id']
        row = by_id[uid]
        request = requests[uid]
        check(row['judge_model'] == p['judge']['model'] and json.loads(row['raw_response']) == row['score'],
              'Wrong judge or raw score')
        validate_score(row['score'], request, schema)
        payload = json.loads(request['user_prompt'])
        check(payload['question'] == questions[item['question_id']]['question'], 'Wrong question')
        result.append(dict(candidate=candidate_id(item), request_id=uid, score=row['score'],
                           answer_sha256=sha256_bytes(payload['assistant_answer'].encode()),
                           state=semantic_state(row['score'])))
    meta = folder / 'samples_meta.json'
    if meta.exists() and 'archive_sha256' in load(meta):
        from script.build_dpo_revision_notebook import FIRST_RUN
        prior = read_jsonl(RESULT / FIRST_RUN / 'qwen/joined_review.jsonl')
        lookup = {(r['question_id'],r['sample_index']): r for r in prior}
        for r in read_jsonl(folder / 'samples.jsonl'):
            if r['kind'] == 'direct' and (r['question_id'], r['sample_index']) in lookup:
                old = lookup[r['question_id'],r['sample_index']]
                result.append(dict(candidate=candidate_id(r), request_id=old['request_id'], score=old['score'],
                                   answer_sha256=sha256_bytes(r['answer'].encode()), state=old['semantic_state']))
    write_jsonl(folder / 'qwen_joined.jsonl', result)
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('folder', type=Path)
    ap.add_argument('archive', type=Path)
    args = ap.parse_args()
    print('Validated scores:', len(join(args.folder, args.archive)))
