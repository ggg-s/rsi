"""Offline checks for Antigravity selection, complete evidence and usage reporting."""

import sys
from pathlib import Path
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from rsi_analysis.models.antigravity_model import AntigravityModel
from rsi_analysis.core.convergence import ModelServiceError


class AntigravityModelTests(unittest.TestCase):
    def result(self, *events, returncode=0):
        return SimpleNamespace(returncode=returncode, stderr='',
                               stdout='\n'.join(json.dumps(row) for row in events))

    def message(self):
        return {'event': 'result', 'result': {'status': 'SUCCESS', 'response': '{"calls":[]}'}}

    @patch('rsi_analysis.models.antigravity_model.shutil.which', return_value='/bin/agy')
    def test_requested_model_and_high_effort_reach_the_cli(self, _):
        result = self.result(
            {'event': 'step_update', 'step_update': {'item': {'type': 'agent_message', 'text': '{"calls":[]}'}}},
            {'event': 'result', 'result': {'status': 'SUCCESS', 'response': '{"calls":[]}', 'usage': {
                'input_tokens': 100, 'cache_read_tokens': 60, 'output_tokens': 15}}}
        )
        with patch('rsi_analysis.models.antigravity_model.subprocess.run', return_value=result) as run:
            model = AntigravityModel('gemini-3.8-flash-high', reasoning_effort='high')
            self.assertEqual(model.respond([{'role': 'user', 'content': 'fixture'}]), '{"calls":[]}')
        command = run.call_args.args[0]
        self.assertEqual(command[command.index('--model') + 1], 'gemini-3.8-flash-high')
        self.assertEqual(command[command.index('--effort') + 1], 'high')
        self.assertIn('--disable-slash-commands', command)
        self.assertIn('--output-format', command)
        self.assertEqual(model.usage_totals, {'prompt_tokens': 100, 'completion_tokens': 15,
            'prompt_cache_hit_tokens': 60, 'prompt_cache_miss_tokens': 40, 'total_tokens': 115})

    @patch('rsi_analysis.models.antigravity_model.shutil.which', return_value='/bin/agy')
    def test_all_source_and_dialogue_survive_the_antigravity_transport(self, _):
        source = [{'read_id': 'target:R1', 'repo': 'target', 'path': 'engine.py',
                   'start': 1, 'end': 200, 'lines': [f'{i} | line_{i}' for i in range(1, 201)]}]
        note = 'historic detail ' * 10000
        messages = [{'role': 'system', 'content': 'controller'}, {'role': 'user', 'content': '{}'},
                    {'role': 'assistant', 'content': note},
                    {'role': 'user', 'content': json.dumps({'work_item': {'kind': 'issue', 'id': 'H1'},
                        'work_reads': source, 'recent_source': source})}]
        with patch('rsi_analysis.models.antigravity_model.subprocess.run', return_value=self.result(self.message())) as run:
            model = AntigravityModel('gemini-3.8-flash-high', reasoning_effort='high')
            model.respond(messages)
        transcript = json.loads(run.call_args.kwargs['input'].split('\n\n', 1)[1])
        self.assertEqual(transcript[2]['content'], note)
        payload = json.loads(transcript[-1]['content'])
        self.assertEqual(payload['source_delivery']['source_character_budget'], None)
        self.assertEqual(len(payload['source_text'][0]['lines']), 200)
        self.assertTrue(any('line_200' in x for x in payload['source_text'][0]['lines']))

    @patch('rsi_analysis.models.antigravity_model.shutil.which', return_value='/bin/agy')
    def test_usage_is_accumulated_and_cleared_on_a_subsequent_failed_call(self, _):
        result = self.result({'event': 'result', 'result': {'response': '{"calls":[]}', 'usage': {
            'input_tokens': 100, 'output_tokens': 15}}})
        failed = self.result({'event': 'error', 'message': 'Requested model unavailable'},
                             returncode=1)
        with patch('rsi_analysis.models.antigravity_model.subprocess.run', side_effect=[result, result, failed]):
            model = AntigravityModel('gemini-3.8-flash-high', reasoning_effort='high')
            for _ in range(2):
                model.respond([])
            with self.assertRaisesRegex(ValueError, 'Requested model unavailable'):
                model.respond([])
        self.assertEqual(model.last_usage, {})
        self.assertEqual(model.usage_totals['total_tokens'], 230)

    @patch('rsi_analysis.models.antigravity_model.shutil.which', return_value='/bin/agy')
    def test_terminal_cli_error_is_not_hidden_by_an_agent_message(self, _):
        failed = self.result(self.message(), {'event': 'error', 'message': 'Model failure'})
        with patch('rsi_analysis.models.antigravity_model.subprocess.run', return_value=failed):
            with self.assertRaisesRegex(ValueError, 'Model failure'):
                AntigravityModel('gemini-3.8-flash-high', reasoning_effort='high').respond([])

    @patch('rsi_analysis.models.antigravity_model.shutil.which', return_value='/bin/agy')
    def test_session_reuse_sends_only_delta_source_and_falls_back_on_error(self, _):
        r1 = [{'read_id': 'target:R1', 'repo': 'target', 'path': 'engine.py',
               'start': 1, 'end': 2, 'lines': ['1 | def a():', '2 |     return 1']}]
        r2 = [{'read_id': 'target:R2', 'repo': 'target', 'path': 'engine.py',
               'start': 3, 'end': 3, 'lines': ['3 | def b():']}]
        msg1 = [{'role': 'system', 'content': 'sys'}, {'role': 'user', 'content': '{}'},
                {'role': 'user', 'content': json.dumps({'work_item': {'id': 'I1'}, 'work_reads': r1})}]
        msg2 = [{'role': 'system', 'content': 'sys'}, {'role': 'user', 'content': '{}'},
                {'role': 'user', 'content': json.dumps({'work_item': {'id': 'I1'}, 'work_reads': r1 + r2})}]

        turn1 = self.result({'event': 'result', 'result': {
            'conversation_id': 'cid-123', 'status': 'SUCCESS', 'response': '{"calls":[]}',
            'usage': {'input_tokens': 1000, 'cache_read_tokens': 0, 'output_tokens': 10}}})
        turn2 = self.result({'event': 'result', 'result': {
            'conversation_id': 'cid-123', 'status': 'SUCCESS', 'response': '{"calls":[]}',
            'usage': {'input_tokens': 1100, 'cache_read_tokens': 950, 'output_tokens': 10}}})
        expired = self.result({'event': 'error', 'message': 'session expired'}, returncode=1)
        fresh = self.result({'event': 'result', 'result': {
            'conversation_id': 'cid-456', 'status': 'SUCCESS', 'response': '{"calls":[]}',
            'usage': {'input_tokens': 1200, 'cache_read_tokens': 0, 'output_tokens': 10}}})

        with patch('rsi_analysis.models.antigravity_model.subprocess.run', side_effect=[turn1, turn2, expired, fresh]) as run:
            model = AntigravityModel('gemini-4-neon-medium')
            model.respond(msg1)
            model.respond(msg2)
            # Turn 2 should pass --conversation cid-123 and only send the new line 3
            cmd2 = run.call_args_list[1].args[0]
            self.assertEqual(cmd2[cmd2.index('--conversation') + 1], 'cid-123')
            delta_payload = json.loads(run.call_args_list[1].kwargs['input'].split('\n\n', 1)[1])
            self.assertEqual(delta_payload['source_text'][0]['lines'], ['3 | def b():'])
            self.assertTrue(delta_payload['source_delivery']['session_reuse'])
            # Turn 3 expires -> transparently falls back to fresh session without --conversation
            model.respond(msg2)
            cmd4 = run.call_args_list[3].args[0]
            self.assertNotIn('--conversation', cmd4)
            self.assertEqual(model.conversation_id, 'cid-456')

    @patch('rsi_analysis.models.antigravity_model.shutil.which', return_value='/bin/agy')
    def test_rate_limit_429_raises_model_service_error_without_session_fallback(self, _):
        turn1 = self.result({'event': 'result', 'result': {
            'conversation_id': 'cid-123', 'status': 'SUCCESS', 'response': '{"calls":[]}'}})
        err_429 = SimpleNamespace(
            returncode=3,
            stdout='',
            stderr='AGY_ERROR: {"short_error":"RESOURCE_EXHAUSTED (code 429): Individual quota reached.","error_code":429}',
        )
        with patch('rsi_analysis.models.antigravity_model.subprocess.run', side_effect=[turn1, err_429]) as run:
            model = AntigravityModel('gemini-4-hydrogen-medium')
            model.respond([{'role': 'user', 'content': 'ok'}])
            with self.assertRaises(ModelServiceError) as ctx:
                model.respond([{'role': 'user', 'content': 'next'}])
            self.assertEqual(ctx.exception.status, 429)
            # Must NOT retry without --conversation on 429
            self.assertEqual(run.call_count, 2)

    @patch('rsi_analysis.models.antigravity_model.shutil.which', return_value='/bin/agy')
    def test_step_update_and_result_usage_are_not_double_counted(self, _):
        res = self.result(
            {'event': 'step_update', 'step_update': {
                'item': {'type': 'agent_message', 'text': '{"calls":[]}'},
                'usage': {'input_tokens': 100, 'cache_read_tokens': 60, 'output_tokens': 15},
            }},
            {'event': 'result', 'result': {
                'status': 'SUCCESS', 'response': '{"calls":[]}',
                'usage': {'input_tokens': 100, 'cache_read_tokens': 60, 'output_tokens': 15},
            }},
        )
        with patch('rsi_analysis.models.antigravity_model.subprocess.run', return_value=res):
            model = AntigravityModel('gemini-4-hydrogen-medium')
            model.respond([{'role': 'user', 'content': 'hi'}])
        self.assertEqual(model.usage_totals['prompt_tokens'], 100)
        self.assertEqual(model.usage_totals['prompt_cache_hit_tokens'], 60)
        self.assertEqual(model.usage_totals['completion_tokens'], 15)

    @patch('rsi_analysis.models.antigravity_model.shutil.which', return_value='/bin/agy')
    def test_session_reuse_deduplicates_observations_read_refs_and_unchanged_state(self, _):
        r1 = [{'read_id': 'target:R1', 'repo': 'target', 'path': 'a.py', 'start': 1, 'end': 2, 'lines': ['1 | x = 1', '2 | y = 2']}]
        r2 = [{'read_id': 'target:R2', 'repo': 'target', 'path': 'b.py', 'start': 1, 'end': 1, 'lines': ['1 | z = 3']}]
        obs1 = [{'tool': 'search_code', 'result': {'matches': ['a.py:1: x = 1'] * 20}}]
        obs2 = [{'tool': 'search_code', 'result': {'matches': ['b.py:1: z = 3']}}]
        long_obs = 'detailed analysis observation ' * 10
        cov = [{'phase': 'ingress', 'status': 'checked', 'observation': long_obs}]

        msg1 = [{'role': 'system', 'content': 'sys'}, {'role': 'user', 'content': '{}'},
                {'role': 'user', 'content': json.dumps({
                    'work_item': {'kind': 'phase', 'id': 'prefill'},
                    'recent_source': r1, 'work_observations': [obs1], 'coverage': cov,
                })}]
        msg2 = [{'role': 'system', 'content': 'sys'}, {'role': 'user', 'content': '{}'},
                {'role': 'user', 'content': json.dumps({
                    'work_item': {'kind': 'phase', 'id': 'prefill'},
                    'recent_source': r1 + r2, 'work_observations': [obs1, obs2], 'coverage': cov,
                })}]
        t1 = self.result({'event': 'result', 'result': {'conversation_id': 'cid-1', 'response': '{"calls":[]}'}})
        t2 = self.result({'event': 'result', 'result': {'conversation_id': 'cid-1', 'response': '{"calls":[]}'}})
        with patch('rsi_analysis.models.antigravity_model.subprocess.run', side_effect=[t1, t2]) as run:
            model = AntigravityModel('gemini-4-neon-medium')
            model.respond(msg1)
            model.respond(msg2)
            delta = json.loads(run.call_args_list[1].kwargs['input'].split('\n\n', 1)[1])
            # Only the new read descriptor R2 and new observation obs2 should be sent on turn 2
            self.assertEqual([e['read_id'] for e in delta['recent_source']], ['target:R2'])
            self.assertEqual(delta['work_observations'], [obs2])
            # Unchanged verbose coverage observation should be compressed
            self.assertEqual(delta['coverage'][0]['observation'], '(unchanged; see prior turn)')

    @patch('rsi_analysis.models.antigravity_model.shutil.which', return_value='/bin/agy')
    def test_session_resets_cleanly_after_max_session_turns(self, _):
        r1 = [{'read_id': 'target:R1', 'repo': 'target', 'path': 'a.py', 'start': 1, 'end': 1, 'lines': ['1 | x = 1']}]
        msg = [{'role': 'system', 'content': 'sys'}, {'role': 'user', 'content': '{}'},
               {'role': 'user', 'content': json.dumps({'work_item': {'id': 'I1'}, 'work_reads': r1})}]
        t1 = self.result({'event': 'result', 'result': {'conversation_id': 'cid-1', 'response': '{"calls":[]}'}})
        t2 = self.result({'event': 'result', 'result': {'conversation_id': 'cid-1', 'response': '{"calls":[]}'}})
        t3 = self.result({'event': 'result', 'result': {'conversation_id': 'cid-2', 'response': '{"calls":[]}'}})
        with patch('rsi_analysis.models.antigravity_model.subprocess.run', side_effect=[t1, t2, t3]) as run:
            model = AntigravityModel('gemini-4-neon-medium', max_session_turns=2)
            model.respond(msg)  # turn 1 (fresh -> cid-1)
            model.respond(msg)  # turn 2 (reuses cid-1)
            model.respond(msg)  # turn 3 (hits max_session_turns=2 -> resets to fresh -> cid-2)
            self.assertNotIn('--conversation', run.call_args_list[0].args[0])
            self.assertIn('--conversation', run.call_args_list[1].args[0])
            self.assertNotIn('--conversation', run.call_args_list[2].args[0])
            self.assertEqual(model.conversation_id, 'cid-2')

    @patch('rsi_analysis.models.antigravity_model.shutil.which', return_value='/bin/agy')
    def test_transient_oauth_eof_retried_but_429_not_retried(self, _):
        import subprocess
        eof_err = subprocess.CompletedProcess(
            ['/bin/agy'], 1, '', 'error: Eligibility check failed: Get "https://www.googleapis.com/oauth2/v2/userinfo": EOF'
        )
        ok_res = self.result({'event': 'result', 'result': {'conversation_id': 'cid-ok', 'response': '{"ok": true}'}})
        with patch('rsi_analysis.models.antigravity_model.subprocess.run', side_effect=[eof_err, ok_res]) as run, \
             patch('rsi_analysis.models.antigravity_model.time.sleep') as sleep_mock:
            model = AntigravityModel('gemini-4-neon-medium')
            out = model.respond([{'role': 'user', 'content': 'hi'}])
            self.assertEqual(out, '{"ok": true}')
            self.assertEqual(run.call_count, 2)
            sleep_mock.assert_called_once()

        # 429 RESOURCE_EXHAUSTED must NEVER be retried immediately
        rl_err = subprocess.CompletedProcess(['/bin/agy'], 1, '', 'RESOURCE_EXHAUSTED error_code":429')
        with patch('rsi_analysis.models.antigravity_model.subprocess.run', side_effect=[rl_err]) as run, \
             patch('rsi_analysis.models.antigravity_model.time.sleep') as sleep_mock:
            model = AntigravityModel('gemini-4-neon-medium')
            with self.assertRaises(ModelServiceError):
                model.respond([{'role': 'user', 'content': 'hi'}])
            self.assertEqual(run.call_count, 1)
            sleep_mock.assert_not_called()


if __name__ == '__main__':
    unittest.main()
