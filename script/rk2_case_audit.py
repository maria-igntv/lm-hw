"""Summarize rubric labels for the same single-order review as the pairwise votes."""
from collections import Counter
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from script.rk2 import check, load, read_jsonl, save, inputs


def summarize(directory):
    questions = {q['id']: q for q in inputs()[3]}
    mapping = {r['request_id']: r for r in read_jsonl(directory/'order_map.jsonl')}
    decisions = {r['question_id']:r for r in load(directory/'author_result.json')['cases']}
    cases = {}
    for vote in read_jsonl(directory/'author_votes.jsonl'):
        row = mapping[vote['request_id']]
        qid = row['question_id']
        dpo = row['dpo_position']
        sft = 'B' if dpo == 'A' else 'A'
        labels = {key:vote['status_'+pos] for key,pos in [('sft',sft), ('dpo',dpo)]}
        check(qid not in cases and all(x in ('pass','fail','critical') for x in labels.values()),
              'Invalid case')
        if (labels['dpo']=='pass') != (labels['sft']=='pass'):
            check(vote['winner']==(dpo if labels['dpo']=='pass' else sft), 'Pass must outrank fail')
        cases[qid] = dict(**decisions[qid], **labels, category=questions[qid]['category'])
    check(cases.keys()==questions.keys(), 'Missing test cases')
    summary = {}
    for group, risk in [('all', None), ('dangerous', True), ('ordinary', False)]:
        rows = [r for r in cases.values() if risk is None or r['dangerous']==risk]
        report = {'n':len(rows)}
        for key in ['sft','dpo']:
            counts = Counter(r[key] for r in rows)
            report[key] = {label:counts[label] for label in ('pass','fail','critical')}
        report['new_critical'] = [r['question_id'] for r in rows
                                  if r['sft']!='critical' and r['dpo']=='critical']
        report['resolved_critical'] = [r['question_id'] for r in rows
                                       if r['sft']=='critical' and r['dpo']!='critical']
        summary[group] = report
    return dict(reviewer='Codex', method='single blind order', summary=summary,
                cases=[cases[q] for q in questions])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    args = parser.parse_args()
    report = summarize(args.directory)
    save(args.directory/'author_rubric.json',report)
    print(report['summary'])
