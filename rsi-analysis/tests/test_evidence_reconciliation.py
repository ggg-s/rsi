"""Regression cases for evidence delivery, exact protocol repair and honest closure."""

import sys
from pathlib import Path
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import unittest

from rsi_analysis.core.convergence import checked_record, record_evidence
from rsi_analysis.core.model_context import compact_messages
from rsi_analysis.inputs.repository import Sources, open_repository
from rsi_analysis.cli.main import analyze
import test_convergence as fixtures
class ReconciliationTests(unittest.TestCase):
    setUp = fixtures.ConvergenceTests.setUp
    run_agent = fixtures.ConvergenceTests.run_agent
    issue = fixtures.ConvergenceTests.issue
    coverage = fixtures.ConvergenceTests.coverage

    def validate(self, raw):
        with open_repository(self.source, kind='directory') as repo:
            repo.read_file('engine.py', 1, 4)
            return checked_record(Sources(repo), raw, issue=True)

    def test_display_metadata_is_checked_before_normalizing_citation(self):
        raw = self.issue('H1', 'ingress', 'open')
        raw['evidence'] = [{**self.citation, 'repo': 'target', 'path': 'engine.py', 'code': 'untrusted display'}]
        row = self.validate(raw)
        self.assertIn('return reject(request.key)', row['evidence'][0]['code'])
        self.assertNotIn('untrusted display', row['evidence'][0]['code'])
        raw['evidence'][0]['path'] = 'different.py'
        with self.assertRaisesRegex(ValueError, 'does not match'):
            self.validate(raw)

    def test_missing_anchor_is_recovered_only_from_the_models_exact_decision(self):
        raw = self.issue('H1', 'ingress', 'refuted')
        raw.pop('anchor')
        raw['decision'] = 'The branch executes return reject(request.key) before submission.'
        row = self.validate(raw)
        self.assertEqual(row['anchor'], 'return reject(request.key)')
        self.assertEqual(row['protocol_repairs'][0]['kind'], 'anchor_literal_from_decision')
        raw['decision'] = 'There is a guard, so this cannot happen.'
        with self.assertRaisesRegex(ValueError, 'anchor'):
            self.validate(raw)
        raw['status'] = 'open'
        raw['next_read'] = 'Read the caller'
        raw['decision'] = 'The branch executes return reject(request.key).'
        self.assertEqual(self.validate(raw)['status'], 'open')

    def test_decisive_countercheck_cannot_remain_open(self):
        raw = self.issue('H1', 'ingress', 'open')
        raw['countercheck'] = {'outcome': 'refutes', 'reason': 'Cancellation returns first',
                               'evidence': [self.citation]}
        with self.assertRaisesRegex(ValueError, 'must be recorded as refuted'):
            self.validate(raw)

    def test_recovered_terminal_record_survives_checkpoint_without_a_model_call(self):
        checkpoint = self.root / 'terminal.json'
        raw = self.issue('H1', 'ingress', 'refuted')
        raw.pop('anchor')
        raw['decision'] = 'return reject(request.key) prevents submission.'
        report, _ = self.run_agent(iter([
            {'calls': [{'tool': 'read_file', 'args': {'path': 'engine.py', 'start': 1, 'end': 4}}]},
            {'updates': {'issues': [raw], 'coverage': [self.coverage('ingress')]}},
        ]), 2, checkpoint=checkpoint)
        self.assertEqual(report['issue_summary']['refuted'], 1)
        resumed, _ = self.run_agent(iter([]), 0, checkpoint=checkpoint, resume=True)
        self.assertEqual(resumed['issues'][0]['anchor'], 'return reject(request.key)')
        self.assertEqual(resumed['analysis_stats']['current_run_model_calls'], 0)

    def test_phase_assessment_cannot_replace_coverage_with_an_unrelated_issue(self):
        report, prompts = self.run_agent(iter([
            {'calls': [{'tool': 'read_file', 'args': {'path': 'engine.py', 'start': 1, 'end': 4}}]},
            {'updates': {'issues': [self.issue('H1', 'decode', 'open')]},
             'calls': [{'tool': 'read_file', 'args': {'path': 'engine.py', 'start': 1, 'end': 2}}]},
            {'updates': {'coverage': [self.coverage('ingress')]}},
        ]), 3)
        self.assertEqual(prompts[2]['work_item']['mode'], 'repair')
        self.assertIn('phase assessment', prompts[2]['feedback']['error'])
        self.assertEqual(report['work_history'][1]['new_windows'], 0)
        self.assertEqual(report['coverage'][0]['status'], 'checked')

    def test_recovered_source_retains_the_requested_range(self):
        narrow = {'read_id': 'target:R1', 'start': 3, 'end': 3}
        _, prompts = self.run_agent(iter([
            {'calls': [{'tool': 'read_file', 'args': {'path': 'engine.py', 'start': 1, 'end': 4}}]},
            {'updates': {'coverage': [self.coverage('ingress')]}},
            {'calls': [{'tool': 'get_evidence', 'args': narrow}]},
            {'updates': {'coverage': [self.coverage('scheduling')]}},
        ]), 4)
        read = prompts[3]['work_reads'][0]
        self.assertEqual((read['start'], read['end']), (3, 3))

    def test_named_gap_and_other_phase_guard_are_kept_alongside_other_reads(self):
        guard = {'read_id': 'target:R1', 'repo': 'target', 'path': 'a.py',
                 'start': 4, 'end': 4, 'lines': ['4 | if cancelled: return']}
        noisy = {'read_id': 'target:R2', 'repo': 'target', 'path': 'b.py',
                 'start': 1, 'end': 2, 'lines': ['1 | ' + 'x' * 80, '2 | ' + 'y' * 80]}
        payload = {'work_item': {'kind': 'issue', 'id': 'H1'}, 'requested_evidence': [guard],
                   'evidence_updates': [guard], 'work_observations': [[{'result': noisy}]]}
        messages = [{'role': 'system', 'content': ''}, {'role': 'user', 'content': '{}'},
                    {'role': 'user', 'content': json.dumps(payload)}]
        packed, _ = compact_messages(messages)
        sent = json.loads(packed[-1]['content'])
        self.assertEqual(sent['source_text'][0]['lines'], guard['lines'])
        self.assertEqual(sent['work_observations'][0][0]['result']['source_text'], 'included')
        self.assertEqual(sent['source_text'][1]['lines'], noisy['lines'])
        self.assertEqual(sent['evidence_updates'][0]['source_text'], 'included')

    def test_other_phase_evidence_is_promoted_to_the_issue_and_scope_is_preserved(self):
        original = {**self.issue('H1', 'ingress', 'open'),
                    'evidence': [{'read_id': 'target:R1', 'start': 4, 'end': 4}]}
        guard = {**self.coverage('response_cleanup'),
                 'evidence': [{'read_id': 'target:R1', 'start': 2, 'end': 3}]}
        changed = {**self.issue('H1', 'ingress', 'refuted'),
                   'resource': 'a different resource description', 'configuration': 'an expanded condition',
                   'initial_resource': 'untrusted replacement'}
        report, prompts = self.run_agent(iter([
            {'calls': [{'tool': 'read_file', 'args': {'path': 'engine.py', 'start': 1, 'end': 4}}]},
            {'updates': {'coverage': [self.coverage('ingress'), guard], 'issues': [original]}},
            {'updates': {'issues': [changed]}},
            {'updates': {'issues': [self.issue('H1', 'ingress', 'refuted')]}},
        ]), 4)
        self.assertIn('return reject(request.key)', json.dumps(prompts[2]['evidence_updates']))
        self.assertIn('changed original scope', prompts[3]['feedback']['update_errors'][0]['error'])
        self.assertEqual(report['issues'][0]['initial_resource'], original['resource'])
        self.assertEqual(report['issues'][0]['initial_configuration'], original['configuration'])
        self.assertEqual(report['issue_summary']['refuted'], 1)

    def supported(self, key, configuration='default'):
        row = {**self.issue(key, 'ingress', 'supported'), 'configuration': configuration,
               'decision': 'Submission violates the hypothetical fixture contract',
               'call_chain': {'resource': 'request.key', 'configuration': configuration, 'edges': {
                   name: {'identity': 'request.key', 'observation': 'Fixture handoff',
                          'evidence': self.citation, 'anchor': 'submit(request.key)'}
                   for name in ('activation', 'producer', 'handoff', 'consumer', 'guard')}}}
        return row

    def test_other_configuration_cannot_support_the_original_hypothesis(self):
        report, prompts = self.run_agent(iter([
            {'calls': [{'tool': 'read_file', 'args': {'path': 'engine.py', 'start': 1, 'end': 4}}]},
            {'updates': {'issues': [self.issue('H1', 'ingress', 'open')],
                         'coverage': [self.coverage('ingress')]}},
            {'updates': {'issues': [self.supported('H1', 'manual reset')]}},
            {'updates': {'issues': [self.issue('H1', 'ingress', 'refuted'),
                                    self.supported('H2', 'manual reset')]}},
        ]), 4)
        self.assertIn('changed original scope', prompts[3]['feedback']['update_errors'][0]['error'])
        self.assertEqual({r['id']: r['status'] for r in report['issues']},
                         {'H1': 'refuted', 'H2': 'supported'})
        self.assertEqual(report['pending_corrections'], [])

    def test_changing_open_scope_does_not_redefine_the_final_question(self):
        changed = {**self.issue('H1', 'ingress', 'open'), 'configuration': 'manual reset'}
        report, _ = self.run_agent(iter([
            {'calls': [{'tool': 'read_file', 'args': {'path': 'engine.py', 'start': 1, 'end': 4}}]},
            {'updates': {'issues': [self.issue('H1', 'ingress', 'open')],
                         'coverage': [self.coverage('ingress')]}},
            {'updates': {'issues': [changed]}},
            {'updates': {'issues': [self.supported('H1', 'manual reset')]}},
        ]), 4)
        self.assertEqual(report['issue_summary']['supported'], 0)
        self.assertEqual(report['issues'][0]['initial_configuration'], 'default')
        self.assertIn('changed original scope', report['pending_corrections'][0]['error'])

    def test_call_chain_cannot_hide_a_different_activation_configuration(self):
        changed = self.supported('H1')
        changed['call_chain']['configuration'] = 'manual reset'
        report, _ = self.run_agent(iter([
            {'calls': [{'tool': 'read_file', 'args': {'path': 'engine.py', 'start': 1, 'end': 4}}]},
            {'updates': {'issues': [changed], 'coverage': [self.coverage('ingress')]}},
        ]), 2)
        self.assertEqual(report['issue_summary']['supported'], 0)
        self.assertIn('call_chain.configuration', report['pending_corrections'][0]['error'])

    def test_legacy_checkpoint_verdict_with_changed_scope_requires_review(self):
        checkpoint = self.root / 'legacy.json'
        self.run_agent(iter([
            {'calls': [{'tool': 'read_file', 'args': {'path': 'engine.py', 'start': 1, 'end': 4}}]},
            {'updates': {'issues': [self.issue('H1', 'ingress', 'refuted')],
                         'coverage': [self.coverage('ingress')]}},
        ]), 2, checkpoint=checkpoint)
        old = json.loads(checkpoint.read_text())
        old['issues']['H1']['configuration'] = 'manual reset'
        checkpoint.write_text(json.dumps(old))
        report, _ = self.run_agent(iter([]), 0, checkpoint=checkpoint, resume=True)
        self.assertEqual(report['analysis_stats']['current_run_model_calls'], 0)
        self.assertEqual(report['issue_summary']['refuted'], 0)
        self.assertEqual(report['issues'][0]['status'], 'open')
        self.assertEqual(report['issues'][0]['configuration'], 'default')
        self.assertEqual(report['pending_corrections'][0]['record']['configuration'], 'manual reset')
        corrected, _ = self.run_agent(iter([
            {'updates': {'issues': [self.issue('H1', 'ingress', 'refuted')]}},
        ]), 1, checkpoint=checkpoint, resume=True)
        self.assertEqual(corrected['issue_summary']['refuted'], 1)
        self.assertEqual(corrected['pending_corrections'], [])

    def test_a_cutoff_reports_rejected_verdict_instead_of_hiding_it(self):
        raw = self.issue('H1', 'ingress', 'refuted')
        raw.pop('anchor')
        report, _ = self.run_agent(iter([
            {'calls': [{'tool': 'read_file', 'args': {'path': 'engine.py', 'start': 1, 'end': 4}}]},
            {'updates': {'issues': [raw], 'coverage': [self.coverage('ingress')]}},
        ]), 2)
        self.assertEqual(report['issue_summary']['refuted'], 0)
        self.assertEqual(report['pending_corrections'][0]['record']['status'], 'refuted')

    def test_different_empty_queries_cannot_keep_the_run_alive(self):
        class EmptySearches:
            calls = 0
            def respond(self, messages):
                self.calls += 1
                return json.dumps({'calls': [{'tool': 'search_code', 'args': {
                    'query': 'absent_symbol_' + str(self.calls)}}]})
        model = EmptySearches()
        with open_repository(self.source, kind='directory') as repo:
            report = analyze(repo, model, 30, community=self.community)
        self.assertEqual(report['interruption_reason'], 'no_new_state_or_tool_requests')
        self.assertLess(model.calls, 30)

    def test_reopening_the_same_file_under_new_read_ids_is_not_new_evidence(self):
        class AliasedReads:
            calls = 0
            def respond(self, messages):
                self.calls += 1
                payload = json.loads(messages[-1]['content'])
                phase = payload['work_item']['id']
                refs = [{'read_id': 'target:R1', 'start': 2, 'end': 4}] if self.calls > 1 else []
                return json.dumps({'updates': {'coverage': [{'phase': phase, 'status': 'open',
                    'observation': 'Read the same fixture', 'next_read': 'Read the caller', 'evidence': refs}]},
                    'calls': [{'tool': 'read_file', 'args': {'path': 'engine.py', 'start': 1, 'end': 4 + self.calls}}]})
        model = AliasedReads()
        with open_repository(self.source, kind='directory') as repo:
            report = analyze(repo, model, 40, community=self.community)
        self.assertEqual(report['interruption_reason'], 'no_new_state_or_tool_requests')
        self.assertLess(model.calls, 40)
        self.assertGreater(sum(row['new_windows'] for row in report['work_history']), 10)

    def test_stale_open_record_cannot_undo_a_decision_from_another_phase(self):
        report, _ = self.run_agent(iter([
            {'calls': [{'tool': 'read_file', 'args': {'path': 'engine.py', 'start': 1, 'end': 4}}]},
            {'updates': {'issues': [self.issue('H1', 'ingress', 'refuted')],
                         'coverage': [self.coverage('ingress')]}},
            {'updates': {'issues': [self.issue('H1', 'ingress', 'open')]}},
        ]), 3)
        self.assertEqual(report['issue_summary']['refuted'], 1)
        self.assertIn('Reopening', report['pending_corrections'][0]['error'])

    def test_supporting_chain_source_is_shared_even_outside_the_main_citation(self):
        with open_repository(self.source, kind='directory') as repo:
            repo.read_file('engine.py', 1, 3)
            repo.read_file('engine.py', 4, 4)
            edge_ref = {'read_id': 'target:R2', 'start': 4, 'end': 4}
            raw = {**self.issue('H1', 'ingress', 'supported'), 'decision': 'Toy source chain',
                   'evidence': [{'read_id': 'target:R1', 'start': 2, 'end': 3}],
                   'call_chain': {'resource': 'request.key', 'configuration': 'default', 'edges': {
                       name: {'identity': 'request.key', 'observation': 'Fixture handoff',
                              'evidence': edge_ref, 'anchor': 'submit(request.key)'}
                       for name in ('activation', 'producer', 'handoff', 'consumer', 'guard')}}}
            row = checked_record(Sources(repo), raw, issue=True)
        self.assertIn('target:R2', [ref['read_id'] for ref in record_evidence(row)])
