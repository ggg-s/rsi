"""Offline checks for Codex selection, complete evidence and usage reporting."""

import sys
from pathlib import Path
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from rsi_analysis.models.codex_model import CodexModel


class CodexModelTests(unittest.TestCase):
    def result(self, *events, returncode=0):
        return SimpleNamespace(returncode=returncode, stderr='',
                               stdout='\n'.join(json.dumps(row) for row in events))

    def message(self):
        return {'type': 'item.completed', 'item': {'type': 'agent_message', 'text': '{"calls":[]}'}}

    @patch('rsi_analysis.models.codex_model.shutil.which', return_value='/bin/codex')
    def test_requested_model_and_high_effort_reach_the_cli(self, _):
        result = self.result(self.message(), {'type': 'turn.completed', 'usage': {
            'input_tokens': 100, 'cached_input_tokens': 60, 'output_tokens': 15}})
        with patch('rsi_analysis.models.codex_model.subprocess.run', return_value=result) as run:
            model = CodexModel('gpt-5.6-sol', reasoning_effort='high')
            self.assertEqual(model.respond([{'role': 'user', 'content': 'fixture'}]), '{"calls":[]}')
        command = run.call_args.args[0]
        self.assertEqual(command[command.index('--model') + 1], 'gpt-5.6-sol')
        self.assertIn('model_reasoning_effort="high"', command)
        self.assertIn('--ignore-user-config', command)
        self.assertIn('--ephemeral', command)
        self.assertIsNone(run.call_args.kwargs['timeout'])
        self.assertEqual(model.usage_totals, {'prompt_tokens': 100, 'completion_tokens': 15,
            'prompt_cache_hit_tokens': 60, 'prompt_cache_miss_tokens': 40, 'total_tokens': 115})

    @patch('rsi_analysis.models.codex_model.shutil.which', return_value='/bin/codex')
    def test_all_source_and_dialogue_survive_the_codex_transport(self, _):
        source = [{'read_id': 'target:R1', 'repo': 'target', 'path': 'engine.py',
                   'start': 1, 'end': 200, 'lines': [f'{i} | line_{i}' for i in range(1, 201)]}]
        note = 'historic detail ' * 10000
        messages = [{'role': 'system', 'content': 'controller'}, {'role': 'user', 'content': '{}'},
                    {'role': 'assistant', 'content': note},
                    {'role': 'user', 'content': json.dumps({'work_item': {'kind': 'issue', 'id': 'H1'},
                        'work_reads': source, 'recent_source': source})}]
        with patch('rsi_analysis.models.codex_model.subprocess.run', return_value=self.result(self.message())) as run:
            model = CodexModel('gpt-5.6-sol', reasoning_effort='high')
            model.respond(messages)
        transcript = json.loads(run.call_args.kwargs['input'].split('\n\n', 1)[1])
        self.assertEqual(transcript[2]['content'], note)
        payload = json.loads(transcript[-1]['content'])
        self.assertEqual(payload['source_delivery']['source_character_budget'], None)
        self.assertEqual(len(payload['source_text'][0]['lines']), 200)
        self.assertTrue(any('line_200' in x for x in payload['source_text'][0]['lines']))

    @patch('rsi_analysis.models.codex_model.shutil.which', return_value='/bin/codex')
    def test_usage_is_accumulated_and_cleared_on_a_subsequent_failed_call(self, _):
        result = self.result(self.message(), {'type': 'turn.completed', 'usage': {
            'input_tokens': 100, 'output_tokens': 15}})
        failed = self.result({'type': 'turn.failed', 'error': {'message': 'Requested model unavailable'}},
                             returncode=1)
        with patch('rsi_analysis.models.codex_model.subprocess.run', side_effect=[result, result, failed]):
            model = CodexModel('gpt-5.6-sol', reasoning_effort='high')
            for _ in range(2):
                model.respond([])
            with self.assertRaisesRegex(ValueError, 'Requested model unavailable'):
                model.respond([])
        self.assertEqual(model.last_usage, {})
        self.assertEqual(model.usage_totals['total_tokens'], 230)

    @patch('rsi_analysis.models.codex_model.shutil.which', return_value='/bin/codex')
    def test_terminal_cli_error_is_not_hidden_by_an_agent_message(self, _):
        failed = self.result(self.message(), {'type': 'turn.failed', 'error': {'message': 'Model failure'}})
        with patch('rsi_analysis.models.codex_model.subprocess.run', return_value=failed):
            with self.assertRaisesRegex(ValueError, 'Model failure'):
                CodexModel('gpt-5.6-sol', reasoning_effort='high').respond([])

    @patch('rsi_analysis.models.codex_model.shutil.which', return_value='/bin/codex')
    def test_reconnect_before_completed_reply_is_not_a_terminal_error(self, _):
        result = self.result(
            {'type': 'error', 'message': 'Reconnecting... 2/5 (workspace routing discovery failed)'},
            {'type': 'error', 'message': 'Reconnecting... 3/5 (stream disconnected before completion)'},
            self.message(), {'type': 'turn.completed', 'usage': {'input_tokens': 12, 'output_tokens': 4}})
        with patch('rsi_analysis.models.codex_model.subprocess.run', return_value=result) as run:
            model = CodexModel()
            self.assertEqual(model.respond([]), '{"calls":[]}')
            self.assertEqual(model.last_transport, {'reconnects': 2, 'retries': 0})
            self.assertEqual(model.usage_totals['total_tokens'], 16)
            run.assert_called_once()

    @patch('rsi_analysis.models.codex_model.shutil.which', return_value='/bin/codex')
    def test_reconnect_requires_fresh_reply_completion_and_clean_exit(self, _):
        notice = {'type': 'error', 'message': 'Reconnecting... 2/5'}
        done = {'type': 'turn.completed'}
        for result in (self.result(notice, self.message()), self.result(self.message(), notice, done),
                       self.result(notice, self.message(), done, returncode=1),
                       self.result({'type': 'turn.failed'}, self.message(), done),
                       self.result({'type': 'error', 'message': 'Unauthorized'}, self.message(), done)):
            with self.subTest(result=result), patch('rsi_analysis.models.codex_model.subprocess.run',
                                                     return_value=result) as run:
                with self.assertRaises(ValueError):
                    CodexModel().respond([])
                run.assert_called_once()

    @patch('rsi_analysis.models.codex_model.shutil.which', return_value='/bin/codex')
    def test_one_early_disconnect_retry_shares_original_timeout(self, _):
        lost = self.result({'type': 'turn.failed', 'error': {'message': 'stream disconnected before completion'}},
                           returncode=1)
        with patch('rsi_analysis.models.codex_model.subprocess.run', side_effect=[lost, lost]) as run, \
             patch('rsi_analysis.models.codex_model.time.monotonic', side_effect=[0, 10, 11]), \
             patch('rsi_analysis.models.codex_model.time.sleep'):
            with self.assertRaisesRegex(ValueError, 'disconnected'):
                CodexModel(timeout=120).respond([])
            self.assertEqual([c.kwargs['timeout'] for c in run.call_args_list], [120, 109])

    @patch('rsi_analysis.models.codex_model.shutil.which', return_value='/bin/codex')
    def test_explicit_endpoint_keeps_model_and_authentication_without_loading_user_config(self, _):
        with patch('rsi_analysis.models.codex_model.subprocess.run', return_value=self.result(self.message())) as run:
            CodexModel('gpt-5.6-sol', reasoning_effort='high',
                       base_url='https://codex.example/v1').respond([])
        command = run.call_args.args[0]
        self.assertIn('model_providers.rsi.base_url="https://codex.example/v1"', command)
        self.assertIn('model_providers.rsi.requires_openai_auth=true', command)
        self.assertIn('model_reasoning_effort="high"', command)
        self.assertIn('--ignore-user-config', command)


if __name__ == '__main__':
    unittest.main()
