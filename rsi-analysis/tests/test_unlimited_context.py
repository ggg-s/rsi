"""Keep complete evidence, observations and dialogue without context-size pruning."""

import sys
from pathlib import Path
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import unittest

import test_convergence as fixtures
from rsi_analysis.core.convergence import focus_evidence
from rsi_analysis.cli.main import analyze
from rsi_analysis.inputs.repository import Sources, open_repository


class UnlimitedContextTests(unittest.TestCase):
    setUp = fixtures.ConvergenceTests.setUp

    def test_no_window_or_cross_item_candidate_count_limit(self):
        (self.source / 'engine.py').write_text(''.join(f'value_{i} = {i}\n' for i in range(12)))
        with open_repository(self.source, kind='directory') as repo:
            reads = [repo.read_file('engine.py', i, i) for i in range(1, 12)]
            selected = {'evidence': [{'read_id': reads[-1]['read_id'], **repo.cite({
                'read_id': reads[-1]['read_id'], 'start': 11, 'end': 11})}]}
            history = [{'kind': 'issue', 'id': 'H1', 'call': i,
                        'observed_evidence': [{'read_id': read['read_id'], 'start': read['start'], 'end': read['end']}],
                        'observed_read_ids': [read['read_id']]}
                       for i, read in enumerate(reads[:-1], 1)]
            shared = [{**read, 'used_by': [{'kind': 'phase', 'id': 'response_cleanup'}]}
                      for read in reads[:-1]]
            context = focus_evidence(Sources(repo), {'kind': 'issue', 'id': 'H1'}, selected, history, shared)
        self.assertEqual(len(context['work_reads']), 10)
        self.assertEqual(len(context['evidence_updates']), 10)

    def test_complete_history_and_observations_survive_resume_with_source_revalidated(self):
        (self.source / 'engine.py').write_text(''.join(f'value_{i} = {i}\n' for i in range(40)))
        checkpoint = self.root / 'unlimited.json'
        captured = []
        class Replay:
            calls = 0
            def respond(self, messages):
                self.calls += 1
                captured.append(messages)
                payload = json.loads(messages[-1]['content'])
                refs = payload.get('read_index', [])
                evidence = [refs[0]['windows'][0]] if refs else []
                return json.dumps({'updates': {'coverage': [{
                    'phase': payload['work_item']['id'], 'status': 'open',
                    'observation': 'review-note-' + str(self.calls),
                    'next_read': 'Read the next source row', 'evidence': evidence}]},
                    'calls': [{'tool': 'read_file', 'args': {
                        'path': 'engine.py', 'start': self.calls, 'end': self.calls}}]})
        model = Replay()
        with open_repository(self.source, kind='directory') as repo:
            analyze(repo, model, 14, community=self.community, checkpoint=checkpoint)
        saved = json.loads(checkpoint.read_text())
        self.assertEqual(len(saved['dialogue_history']['phase:ingress']), 4)
        self.assertEqual(len(saved['observations']['phase:ingress']), 4)
        self.assertEqual(len(json.loads(captured[-1][-1]['content'])['recent_source']), 13)
        saved['assessment_focus'] = {'kind': 'phase', 'id': 'ingress'}
        old_feedback = json.loads(saved['dialogue_history']['phase:ingress'][0][1]['content'])
        old_feedback['results'][0]['result']['lines'] = ['forged retained source']
        saved['dialogue_history']['phase:ingress'][0][1]['content'] = json.dumps(old_feedback)
        checkpoint.write_text(json.dumps(saved))
        with open_repository(self.source, kind='directory') as repo:
            analyze(repo, model, 1, community=self.community, checkpoint=checkpoint, resume=True)
        self.assertTrue(any(json.loads(message['content'])['updates']['coverage'][0]['observation'] == 'review-note-1'
                            for message in captured[-1] if message['role'] == 'assistant'))
        self.assertFalse(any('forged retained source' in message['content'] for message in captured[-1]))

    def test_rejected_reply_is_not_truncated(self):
        checkpoint = self.root / 'rejected.json'
        rejected = 'invalid response ' + 'x' * 30000
        class Replay:
            calls = 0
            def respond(self, messages):
                self.calls += 1
                if self.calls == 1:
                    return json.dumps({'calls': [{'tool': 'read_file', 'args': {
                        'path': 'engine.py', 'start': 1, 'end': 4}}]})
                return rejected
        with open_repository(self.source, kind='directory') as repo:
            analyze(repo, Replay(), 2, community=self.community, checkpoint=checkpoint)
        saved = json.loads(checkpoint.read_text())
        self.assertEqual(saved['item_feedback']['phase:ingress']['rejected_reply'], rejected)
        self.assertEqual(len(saved['dialogue_history']['phase:ingress']), 1)
