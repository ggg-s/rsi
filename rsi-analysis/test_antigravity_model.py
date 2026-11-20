"""Offline checks for Antigravity selection, complete evidence and usage reporting."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from antigravity_model import AntigravityModel


class AntigravityModelTests(unittest.TestCase):
    def result(self, *events, returncode=0):
        return SimpleNamespace(returncode=returncode, stderr='',
                               stdout='\n'.join(json.dumps(row) for row in events))

    def message(self):
        return {'event': 'result', 'result': {'status': 'SUCCESS', 'response': '{"calls":[]}'}}

    @patch('antigravity_model.shutil.which', return_value='/bin/agy')
    def test_requested_model_and_high_effort_reach_the_cli(self, _):
        result = self.result(
            {'event': 'step_update', 'step_update': {'item': {'type': 'agent_message', 'text': '{"calls":[]}'}}},
            {'event': 'result', 'result': {'status': 'SUCCESS', 'response': '{"calls":[]}', 'usage': {
                'input_tokens': 100, 'cache_read_tokens': 60, 'output_tokens': 15}}}
        )
        with patch('antigravity_model.subprocess.run', return_value=result) as run:
            model = AntigravityModel('gemini-3.8-flash-high', reasoning_effort='high')
            self.assertEqual(model.respond([{'role': 'user', 'content': 'fixture'}]), '{"calls":[]}')
        command = run.call_args.args[0]
        self.assertEqual(command[command.index('--model') + 1], 'gemini-3.8-flash-high')
        self.assertEqual(command[command.index('--effort') + 1], 'high')
        self.assertIn('--disable-slash-commands', command)
        self.assertIn('--output-format', command)
        self.assertEqual(model.usage_totals, {'prompt_tokens': 100, 'completion_tokens': 15,
            'prompt_cache_hit_tokens': 60, 'prompt_cache_miss_tokens': 40, 'total_tokens': 115})

    @patch('antigravity_model.shutil.which', return_value='/bin/agy')
    def test_all_source_and_dialogue_survive_the_antigravity_transport(self, _):
        source = [{'read_id': 'target:R1', 'repo': 'target', 'path': 'engine.py',
                   'start': 1, 'end': 200, 'lines': [f'{i} | line_{i}' for i in range(1, 201)]}]
        note = 'historic detail ' * 10000
        messages = [{'role': 'system', 'content': 'controller'}, {'role': 'user', 'content': '{}'},
                    {'role': 'assistant', 'content': note},
                    {'role': 'user', 'content': json.dumps({'work_item': {'kind': 'issue', 'id': 'H1'},
                        'work_reads': source, 'recent_source': source})}]
        with patch('antigravity_model.subprocess.run', return_value=self.result(self.message())) as run:
            model = AntigravityModel('gemini-3.8-flash-high', reasoning_effort='high')
            model.respond(messages)
        transcript = json.loads(run.call_args.kwargs['input'].split('\n\n', 1)[1])
        self.assertEqual(transcript[2]['content'], note)
        payload = json.loads(transcript[-1]['content'])
        self.assertEqual(payload['source_delivery']['source_character_budget'], None)
        self.assertEqual(len(payload['source_text'][0]['lines']), 200)
        self.assertTrue(any('line_200' in x for x in payload['source_text'][0]['lines']))

    @patch('antigravity_model.shutil.which', return_value='/bin/agy')
    def test_usage_is_accumulated_and_cleared_on_a_subsequent_failed_call(self, _):
        result = self.result({'event': 'result', 'result': {'response': '{"calls":[]}', 'usage': {
            'input_tokens': 100, 'output_tokens': 15}}})
        failed = self.result({'event': 'error', 'message': 'Requested model unavailable'},
                             returncode=1)
        with patch('antigravity_model.subprocess.run', side_effect=[result, result, failed]):
            model = AntigravityModel('gemini-3.8-flash-high', reasoning_effort='high')
            for _ in range(2):
                model.respond([])
            with self.assertRaisesRegex(ValueError, 'Requested model unavailable'):
                model.respond([])
        self.assertEqual(model.last_usage, {})
        self.assertEqual(model.usage_totals['total_tokens'], 230)

    @patch('antigravity_model.shutil.which', return_value='/bin/agy')
    def test_terminal_cli_error_is_not_hidden_by_an_agent_message(self, _):
        failed = self.result(self.message(), {'event': 'error', 'message': 'Model failure'})
        with patch('antigravity_model.subprocess.run', return_value=failed):
            with self.assertRaisesRegex(ValueError, 'Model failure'):
                AntigravityModel('gemini-3.8-flash-high', reasoning_effort='high').respond([])


if __name__ == '__main__':
    unittest.main()
