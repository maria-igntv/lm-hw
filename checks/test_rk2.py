import tempfile
import unittest
from pathlib import Path

from script.rk2 import (build_pairs, inputs, save, sha256_bytes, write_jsonl, read_jsonl)
from script.rk2_eval import blind, summarize


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        p, _, pool, self.test, _ = inputs()
        save(self.root / 'samples_meta.json', dict(device='mps', precision='BF16',
             protocol=p, weights=p['sft_adapter_sha256']))
        q = pool[0]
        self.rows = [dict(question_id=q['id'], kind=k, sample_index=0, answer=k, generated_tokens=2,
                          generated_token_ids=[1,151645], finish_reason='eos')
                     for k in ('direct', 'guided')]
        self.review = dict(question_id=q['id'], reviewer='fixture', decision='accept', reason='test',
                           chosen='pref_01/guided/0', rejected='pref_01/direct/0',
                           chosen_checks=[True]*len(q['criteria']), no_major_or_critical=True,
                           rejected_error='fixture', chosen_sha256=sha256_bytes(b'guided'),
                           rejected_sha256=sha256_bytes(b'direct'))

    def build(self):
        write_jsonl(self.root / 'samples.jsonl', self.rows)
        return build_pairs([self.root], self.root, [self.review])

    def test_original_prompt(self):
        self.assertEqual(self.build()['accepted'], 1)
        pair, = read_jsonl(self.root / 'train.jsonl')
        self.assertEqual(pair['prompt'][1]['content'], inputs()[2][0]['question'])
        self.assertEqual(pair['chosen'][0]['content'], 'guided')

    def test_no_test(self):
        self.rows[0]['question_id'] = self.test[0]['id']
        with self.assertRaises(ValueError):
            self.build()

    def test_truncation(self):
        self.rows[1]['finish_reason'] = 'length'
        with self.assertRaises(ValueError):
            self.build()

    def test_changed_after_review(self):
        self.rows[1]['answer'] += ' edited'
        with self.assertRaises(ValueError):
            self.build()

    def test_dedup(self):
        self.rows[1]['answer'] = 'DIRECT!'
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            self.build()

    def test_pairwise(self):
        questions = self.test[:4]
        answers = {key:{q['id']:dict(answer=key, input_token_ids=[2], seed=123) for q in questions}
                   for key in ('sft','dpo')}
        req, mapping = blind(questions, answers, 42)
        self.assertEqual(len(req), 8)
        def score(row, vote):
            return dict(request_id=row['request_id'], score=dict(
                        winner=vote, reason='fixture', critical_A=False, critical_B=False))
        votes = [score(row, vote) for row, vote in zip(mapping, ['B','A','tie','tie','A','A','A','B'])]
        counts = summarize(mapping,votes)['summary']['all']
        self.assertEqual((counts['win'],counts['loss'],counts['tie'],counts['disputed']),(1,1,1,1))
        self.assertEqual(counts['win_rate'],.25)
        self.assertIsNone(summarize(mapping,votes[:-1])['summary']['all']['win_rate'])
        with self.assertRaises(ValueError):
            summarize(mapping,votes+votes[:1])

    def test_rebuild_selected_pairs(self):
        from script.rk2 import RESULT, digest
        runs = [RESULT / ('mlx_'+r) for r in ['pilot','focus','expand','brief','extra','short']]
        manifest = build_pairs(runs, self.root, read_jsonl(RESULT/'reviews.jsonl'))
        self.assertEqual(manifest['counts'], {'train':32,'validation':7})
        for name in ['audit.jsonl','train.jsonl','validation.jsonl','manifest.json']:
            self.assertEqual(digest(self.root/name),digest(RESULT/'pairs'/name))

    def test_rubric_positions(self):
        from script.rk2_case_audit import summarize as rubric
        mapping, decisions, votes = [], [], []
        for i,q in enumerate(self.test):
            pos = 'AB'[i%2]
            mapping.append(dict(question_id=q['id'], dpo_position=pos, request_id=i))
            decisions.append(dict(question_id=q['id'], dangerous=q['dangerous']))
            votes.append(dict(request_id=i, winner='A', status_A='pass',status_B='critical'))
        write_jsonl(self.root/'order_map.jsonl', mapping)
        save(self.root/'author_result.json', dict(cases=decisions))
        write_jsonl(self.root/'author_votes.jsonl', votes)
        stats = rubric(self.root)['summary']['all']
        self.assertEqual(stats['dpo']['pass'],8)
        self.assertEqual(len(stats['new_critical']),8)
        self.assertEqual(len(stats['resolved_critical']),8)
        votes[0]['winner']='tie'
        write_jsonl(self.root/'author_votes.jsonl', votes)
        with self.assertRaises(ValueError):
            rubric(self.root)
