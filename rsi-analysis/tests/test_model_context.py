"""Check transmitted evidence remains traceable after packing overlapping reads."""

import sys
from pathlib import Path
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import io
import json
import unittest
from unittest.mock import patch

from rsi_analysis.cli.main import ChatModel
from rsi_analysis.core.model_context import compact_messages


class ModelContextTests(unittest.TestCase):
    def messages(self, payload):
        return [{"role": "system", "content": "Investigate"},
                {"role": "user", "content": json.dumps({"scope": "同一源码"})},
                {"role": "assistant", "content": json.dumps({"calls": [{"tool": "read_file", "args": {"path": "a.py"}}]})},
                {"role": "user", "content": json.dumps(payload)}]

    def read(self, rid, start, lines):
        return {"repo": "target", "read_id": rid, "path": "a.py", "start": start,
                "end": start + len(lines) - 1, "lines": lines}

    def test_overlapping_source_is_sent_once_and_read_ids_remain_available(self):
        a = self.read("target:R1", 1, ["1 | value = 1", "2 | return value"])
        b = self.read("target:R2", 2, ["2 | return value", "3 | cleanup()"])
        original = self.messages({"work_item": {"id": "I1"}, "work_evidence": [a],
                                  "work_reads": [b], "shared_evidence": [a]})
        packed, stats = compact_messages(original)
        payload = json.loads(packed[-1]["content"])
        self.assertEqual(payload["source_text"][0]["lines"],
                         ["1 | value = 1", "2 | return value", "3 | cleanup()"])
        self.assertEqual(payload["work_reads"][0]["read_id"], "target:R2")
        self.assertEqual(payload["work_reads"][0]["source_text"], "included")
        self.assertIn('"lines"', original[-1]["content"])
        self.assertEqual(json.loads(packed[2]["content"])["calls"][0]["tool"], "read_file")
        self.assertEqual(len(packed), len(original))
        self.assertNotIn('\\u', packed[1]["content"])

    def test_all_source_survives_the_former_character_limit(self):
        reads = [self.read(f"target:R{i+1}", i * 40 + 1,
                 [f"{i*40+j+1} | value_{i}_{j} = " + "x" * 300 for j in range(40)])
                 for i in range(4)]
        packed, stats = compact_messages(self.messages({
            "work_item": {"id": "I1"}, "work_observations": [[{"result": reads[-1]}]],
            "shared_evidence": reads,
        }))
        payload = json.loads(packed[-1]["content"])
        self.assertEqual(len(payload["source_text"][0]["lines"]), 160)
        self.assertGreater(stats["included_source_characters"], 24000)
        self.assertIsNone(payload["source_delivery"]["source_character_budget"])
        self.assertTrue(all(row["source_text"] == "included" for row in payload["shared_evidence"]))

    def test_long_dialogue_is_preserved_and_historical_source_is_deduplicated(self):
        source = self.read("target:R1", 1, ["1 | check_guard()"])
        messages = self.messages({"work_item": {"id": "I1"}, "shared_evidence": [source]})
        long_note = "historical reasoning " * 2000
        messages[2:-1] = [
            {"role": "assistant", "content": long_note},
            {"role": "user", "content": json.dumps({"results": [{"result": source}]})},
        ]
        packed, _ = compact_messages(messages)
        self.assertEqual(packed[2]["content"], long_note)
        self.assertEqual(len(packed), len(messages))
        payload = json.loads(packed[-1]["content"])
        self.assertEqual(payload["source_text"][0]["lines"], source["lines"])
        self.assertEqual(json.loads(packed[3]["content"])["results"][0]["result"]["source_text"], "included")

    def test_history_beyond_window_is_truncated_but_repair_turns_are_kept(self):
        """Smart truncation: old turns beyond max_history_turns are dropped; repair turns are retained."""
        source = self.read("target:R1", 1, ["1 | check_guard()"])
        messages = [
            {"role": "system", "content": "Investigate"},
            {"role": "user", "content": json.dumps({"scope": "ctx"})},
        ]
        # Build 30 history turns (15 assistant+user pairs); embed a repair turn at pair 2.
        for i in range(15):
            messages.append({"role": "assistant", "content": json.dumps({"calls": [{"tool": "list_files", "args": {}}]})})
            if i == 2:
                # Repair user turn — must always be retained regardless of window.
                messages.append({"role": "user", "content": json.dumps({"error": "bad schema", "results": []})})
            else:
                messages.append({"role": "user", "content": json.dumps({"results": []})})
        messages.append({"role": "user", "content": json.dumps({
            "work_item": {"id": "I1"}, "shared_evidence": [source]})})

        # With max_history_turns=10 only last 10 turns + the repair turn should survive.
        packed, stats = compact_messages(messages, max_history_turns=10)
        # Total history turns = 30 (15 pairs). Repair turn is at index 4 (0-based pair turns).
        self.assertIn("truncated_history_turns", stats)
        self.assertGreater(stats["truncated_history_turns"], 0)
        # The repair user turn content must appear in packed.
        repair_found = any(
            "bad schema" in msg["content"]
            for msg in packed if msg["role"] == "user"
        )
        self.assertTrue(repair_found, "Repair turn must survive truncation")
        # Source is still in the final payload.
        payload = json.loads(packed[-1]["content"])
        self.assertEqual(payload["source_text"][0]["lines"], source["lines"])

    def test_short_dialogue_below_window_is_not_truncated(self):
        """When history is within max_history_turns, nothing is truncated."""
        source = self.read("target:R1", 1, ["1 | value = 1"])
        messages = self.messages({"work_item": {"id": "I1"}, "shared_evidence": [source]})
        # Only 1 pair in history (messages[2:-1] = 2 turns), well within window.
        packed, stats = compact_messages(messages, max_history_turns=24)
        self.assertNotIn("truncated_history_turns", stats)
        self.assertEqual(len(packed), len(messages))

    def test_wire_usage_is_recorded_even_for_a_blank_billed_reply(self):
        client = ChatModel("http://local.test/chat/completions", "fixture", None)
        body = {"choices": [{"message": {"content": ""}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 5, "total_tokens": 125,
                          "prompt_cache_hit_tokens": 80, "ignored_flag": True}}
        with patch.object(client.opener, "open", return_value=io.BytesIO(json.dumps(body).encode())):
            self.assertEqual(client.respond(self.messages({"work_item": {"id": "I1"}})), "")
        self.assertEqual(client.usage_totals["total_tokens"], 125)
        self.assertEqual(client.last_usage["prompt_cache_hit_tokens"], 80)
        self.assertNotIn("ignored_flag", client.last_usage)

    def test_repeated_large_reads_shrink_without_merging_different_repositories(self):
        lines = [f"{i} | field_{i} = " + "x" * 80 for i in range(1, 41)]
        read = self.read("target:R1", 1, lines)
        upstream = {**self.read("upstream:R1", 1, ["1 | upstream_guard()"]), "repo": "upstream"}
        packed, stats = compact_messages(self.messages({
            "work_item": {"id": "I1"}, "work_reads": [read] * 4,
            "shared_evidence": [read] * 4 + [upstream],
        }))
        self.assertLess(stats["sent_characters"], stats["original_characters"] / 2)
        payload = json.loads(packed[-1]["content"])
        self.assertEqual(len(payload["source_text"]), 2)
        self.assertEqual(payload["source_text"][0]["lines"], lines)
        self.assertEqual(payload["source_text"][1]["lines"], ["1 | upstream_guard()"])

    def test_native_investigation_keeps_actions_and_usage_without_json_text_filter(self):
        client = ChatModel("https://api.deepseek.com/chat/completions", "fixture", None)
        action = {"calls": [{"tool": "list_files", "args": {"repo": "target"}}]}
        body = {"choices": [{"message": {"content": None, "tool_calls": [{
            "type": "function", "function": {"name": "investigation_step", "arguments": json.dumps(action)}}]}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 5}}
        with patch.object(client.opener, "open", return_value=io.BytesIO(json.dumps(body).encode())) as send:
            result = json.loads(client.respond(self.messages({"work_item": {"id": "I1"}})))
        self.assertEqual(result["calls"], action["calls"])
        self.assertEqual(client.usage_totals["prompt_tokens"], 120)
        request = json.loads(send.call_args.args[0].data)
        tool_names = [t["function"]["name"] for t in request["tools"]]
        self.assertIn("read_file", tool_names)
        self.assertIn("report_discovery", tool_names)
        self.assertIn("update_issue", tool_names)
        self.assertIn("finish_review", tool_names)
        self.assertEqual(request["tool_choice"], "auto")
        self.assertNotIn("response_format", request)
        self.assertNotIn("thinking", request)

    def test_native_transport_preserves_truncated_discovery_for_controller_recovery(self):
        client = ChatModel("https://api.deepseek.com/chat/completions", "fixture", None)
        broken = '{"updates":{"issues":[{"hypothesis":"late write"'
        body = {"choices": [{"message": {"tool_calls": [{
            "type": "function", "function": {"name": "investigation_step", "arguments": broken}}]}}]}
        with patch.object(client.opener, "open", return_value=io.BytesIO(json.dumps(body).encode())):
            self.assertEqual(client.respond(self.messages({"work_item": {"id": "I1"}})), broken)

    def test_native_transport_rejects_unknown_function_instead_of_guessing_action(self):
        client = ChatModel("https://api.deepseek.com/chat/completions", "fixture", None)
        body = {"choices": [{"message": {"content": None, "tool_calls": [{
            "type": "function", "function": {"name": "different_function", "arguments": "{}"}}]}}],
            "usage": {"total_tokens": 5}}
        with patch.object(client.opener, "open", return_value=io.BytesIO(json.dumps(body).encode())):
            with self.assertRaisesRegex(ValueError, "investigation_step"):
                client.respond(self.messages({"work_item": {"id": "I1"}}))
        self.assertEqual(client.usage_totals["total_tokens"], 5)

    def test_chat_model_sends_reasoning_effort_for_newapi_chat_endpoints(self):
        client = ChatModel("http://newapi.internal/v1/chat/completions", "deepseek-flash", "k", reasoning_effort="high")
        body = {"choices": [{"message": {"content": '{"calls":[]}'}}], "usage": {"total_tokens": 12}}
        with patch.object(client.opener, "open", return_value=io.BytesIO(json.dumps(body).encode())) as send:
            result = client.respond([{"role": "system", "content": "s"}, {"role": "user", "content": "{}"}])
        self.assertEqual(result, '{"calls":[]}')
        request = json.loads(send.call_args.args[0].data)
        self.assertEqual(request["model"], "deepseek-flash")
        self.assertEqual(request["reasoning_effort"], "high")
        self.assertEqual(request["response_format"], {"type": "json_object"})
        self.assertEqual(client.timeout, 300)

    def test_chat_model_auto_json_object_falls_back_on_http_400(self):
        from urllib.error import HTTPError
        client = ChatModel("http://proxy.internal/v1/chat/completions", "deepseek-flash", "k")
        self.assertTrue(client.json_object)
        ok_body = io.BytesIO(json.dumps({"choices": [{"message": {"content": '{"calls":[]}'}}]}).encode())
        err400 = HTTPError(client.url, 400, "Bad Request", {}, None)
        with patch.object(client.opener, "open", side_effect=[err400, ok_body]) as send:
            self.assertEqual(client.respond([{"role": "user", "content": "{}"}]), '{"calls":[]}')
        self.assertFalse(client.json_object)
        self.assertEqual(send.call_count, 2)
        second_req = json.loads(send.call_args_list[1].args[0].data)
        self.assertNotIn("response_format", second_req)

    def test_chat_model_bounded_timeout_and_transient_gateway_retry(self):
        from rsi_analysis.cli.main import resolve_model_timeout
        client = ChatModel("http://newapi.internal/v1/chat/completions", "deepseek-flash", "k", timeout=None)
        self.assertEqual(client.timeout, 300)
        self.assertIsNone(resolve_model_timeout(0))
        ok_body = io.BytesIO(json.dumps({"choices": [{"message": {"content": '{"calls":[]}'}}]}).encode())
        with patch("rsi_analysis.cli.main.time.sleep"), \
                patch.object(client.opener, "open", side_effect=[TimeoutError("gateway stalled"), ok_body]) as send:
            self.assertEqual(client.respond([{"role": "user", "content": "{}"}]), '{"calls":[]}')
            self.assertEqual(send.call_count, 2)
            self.assertEqual(send.call_args.kwargs["timeout"], 300)

    def test_native_transport_normalizes_direct_source_tool_calls(self):
        from rsi_analysis.core.convergence import decode_action
        client = ChatModel("http://proxy.internal/v1/chat/completions", "deepseek-flash", "k")
        body = {"choices": [{"message": {"content": None, "tool_calls": [
            {"type": "function", "function": {"name": "read_file", "arguments": '{"repo":"target","path":"a.py","start":1,"end":20}}'}},
            {"type": "", "function": {"name": "functions.search_code", "arguments": {"repo": "target", "query": "foo"}}},
            {"type": "function", "function": {"name": "read_change", "arguments": '{"path":"a.py"}'}},
            {"type": "function", "function": {"name": "report_discovery", "arguments": '{"hypothesis":"h","trigger":"t","evidence":["target:R1:1-2"],"impact":"crash"}'}},
            {"type": "function", "function": {"name": "update_issue", "arguments": '{"id":"I1","status":"open","evidence":["target:R1:1-2"],"observation":"obs","next_read":"next"}'}},
            {"type": "function", "function": {"name": "update_coverage", "arguments": '{"phase":"prefill","status":"checked","observation":"ok","evidence":["target:R1:1-2"]}'}},
        ]}}]}
        with patch.object(client.opener, "open", return_value=io.BytesIO(json.dumps(body).encode())):
            raw = client.respond(self.messages({"work_item": {"id": "I1"}}))
        action = decode_action(raw)
        self.assertEqual([c["tool"] for c in action["calls"]], ["read_file", "search_code", "read_change"])
        self.assertEqual(len(action["updates"]["issues"]), 2)
        self.assertEqual(len(action["updates"]["coverage"]), 1)

    def test_pr_sharding_splits_oversized_subsystem_into_balanced_shards(self):
        from rsi_analysis.inputs.pr_sharding import cluster_pr_paths
        paths = [
            "vllm/config.py",
            "vllm/engine/arg_utils.py",
            "vllm/distributed/eplb/eplb_state.py",
            "vllm/distributed/eplb/rebalance_algo.py",
            "vllm/v1/worker/gpu_model_runner.py",
            "vllm/v1/worker/gpu_worker.py",
            "vllm/model_executor/layers/fused_moe/layer.py",
            *[f"vllm/model_executor/layers/quantization/q{i}.py" for i in range(9)],
            "vllm/model_executor/models/deepseek_v2.py",
            "vllm/model_executor/models/interfaces.py",
        ]
        shards = cluster_pr_paths(paths, max_clusters=4)
        self.assertEqual(len(shards), 4)
        self.assertLessEqual(max(len(s["paths"]) for s in shards), 6)
        self.assertTrue(any("vllm/model_executor/models/deepseek_v2.py" in s["paths"] for s in shards))

    def test_pr_sharding_includes_patch_files_as_production_paths(self):
        from rsi_analysis.inputs.pr_sharding import is_production_path, split_production_paths
        self.assertTrue(is_production_path("patches/vllm-v0.30.0-kv-offload.patch"))
        self.assertTrue(is_production_path("patches/fix.diff"))
        self.assertFalse(is_production_path("tests/fixtures/sample.patch"))
        prod, non_prod = split_production_paths([
            "patches/vllm-v0.30.0-kv-offload.patch",
            "vllm_ascend/worker/worker.py",
            "tests/ut/test_worker.py",
            "README.md",
        ])
        self.assertIn("patches/vllm-v0.30.0-kv-offload.patch", prod)
        self.assertIn("vllm_ascend/worker/worker.py", prod)
        self.assertEqual(len(non_prod), 2)

    def test_ensure_git_upstream_upgrades_non_git_export_to_cached_git_repo(self):
        import subprocess
        import tempfile
        from pathlib import Path
        from rsi_analysis.inputs.repository import ensure_git_upstream_for_target
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            plugin = root / "vllm-ascend"
            (plugin / "vllm_ascend").mkdir(parents=True)
            (plugin / "vllm_ascend" / "__init__.py").write_text("", encoding="utf-8")
            export_up = root / "export_vllm"
            (export_up / "vllm").mkdir(parents=True)
            (export_up / "vllm" / "__init__.py").write_text("", encoding="utf-8")
            cache_root = root / "cache"
            git_up = cache_root / "vllm"
            (git_up / "vllm").mkdir(parents=True)
            (git_up / "vllm" / "__init__.py").write_text("", encoding="utf-8")
            subprocess.run(["git", "-C", str(git_up), "init", "-q"], check=True)
            subprocess.run(["git", "-C", str(git_up), "add", "."], check=True)
            subprocess.run(
                ["git", "-C", str(git_up), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init"],
                check=True,
            )
            upgraded = ensure_git_upstream_for_target(plugin, None, export_up, search_roots=[cache_root])
            self.assertEqual(Path(upgraded).resolve(), git_up.resolve())

    def test_decode_action_recovers_trailing_brace_and_split_updates(self):
        from rsi_analysis.core.convergence import decode_action
        extra_brace = '{"calls": [{"tool": "read_file", "args": {"repo": "target", "path": "a.py", "start": 1, "end": 10}}], "updates": {"issues": [{"id": "I1", "status": "open", "observation": "ok"}]}}}'
        a1 = decode_action(extra_brace)
        self.assertEqual(len(a1["calls"]), 1)
        self.assertEqual(a1["updates"]["issues"][0]["id"], "I1")

        split_updates = '{"calls": [{"tool": "list_files", "args": {"repo": "target"}}]}, "updates": {"issues": [{"id": "I2", "status": "open", "observation": "split"}]}}'
        a2 = decode_action(split_updates)
        self.assertEqual(len(a2["calls"]), 1)
        self.assertEqual(a2["updates"]["issues"][0]["id"], "I2")

    def test_custom_gateway_forces_required_tool_choice_and_two_stage_400_fallback(self):
        from urllib.error import HTTPError
        from rsi_analysis.core.convergence import decode_action

        client = ChatModel("http://newapi.internal/v1/chat/completions", "deepseek-flash", "k", reasoning_effort="high")
        self.assertEqual(client.native_tool_choice, "required")
        err400 = HTTPError(client.url, 400, "tool_choice required unsupported in thinking mode", {}, None)
        # Stage 1 fallback: HTTP 400 downgrades tool_choice required -> auto WITHOUT disabling native tools!
        tool_reply = {
            "choices": [{
                "message": {
                    "content": None,
                    "tool_calls": [{
                        "type": "function",
                        "function": {
                            "name": "update_issue",
                            # Include unescaped inner quotes + raw newline inside native tool arguments!
                            "arguments": '{"id":"I1","status":"open","observation":"注释写了 "todo: need cann update in 8.5.0"\n且继续执行","evidence":[{"read_id":"target:R1","start":1,"end":4}],"next_read":"check caller"}',
                        },
                    }],
                }
            }]
        }
        with patch.object(client.opener, "open", side_effect=[err400, io.BytesIO(json.dumps(tool_reply).encode())]) as send:
            raw = client.respond(self.messages({"work_item": {"id": "I1"}}))
        self.assertEqual(send.call_count, 2)
        first_req = json.loads(send.call_args_list[0].args[0].data)
        second_req = json.loads(send.call_args_list[1].args[0].data)
        self.assertEqual(first_req["tool_choice"], "required")
        self.assertEqual(second_req["tool_choice"], "auto")
        self.assertIn("tools", second_req)
        self.assertTrue(client.native_investigation)
        parsed = decode_action(raw)
        self.assertIn('todo: need cann update in 8.5.0', parsed["updates"]["issues"][0]["observation"])

    def test_native_transport_retries_once_when_gateway_bypasses_tool_calls_with_broken_prose(self):
        from rsi_analysis.core.convergence import decode_action

        client = ChatModel("https://api.deepseek.com/chat/completions", "deepseek-chat", "k")
        broken_prose = {"choices": [{"message": {"content": "好的，我将更新覆盖度但忘记输出 JSON"}}], "usage": {"prompt_tokens": 10}}
        valid_tool_call = {
            "choices": [{
                "message": {
                    "content": None,
                    "tool_calls": [{
                        "type": "function",
                        "function": {
                            "name": "update_coverage",
                            "arguments": '{"phase":"scheduling","status":"checked","observation":"ok","evidence":["target:R1:1-4"]}',
                        },
                    }],
                }
            }],
            "usage": {"prompt_tokens": 15},
        }
        with patch.object(
            client.opener,
            "open",
            side_effect=[
                io.BytesIO(json.dumps(broken_prose).encode()),
                io.BytesIO(json.dumps(valid_tool_call).encode()),
            ],
        ) as send:
            raw = client.respond(self.messages({"work_item": {"kind": "phase", "id": "scheduling"}}))
        self.assertEqual(send.call_count, 2)
        self.assertEqual(client.usage_totals["prompt_tokens"], 25)
        parsed = decode_action(raw)
        self.assertEqual(parsed["updates"]["coverage"][0]["phase"], "scheduling")

    def test_native_wire_projects_converge_prompt_and_history_into_pure_openai_tool_calls(self):
        from rsi_analysis.paths_util import RESOURCES_DIR
        from rsi_analysis.core.model_context import NATIVE_INVESTIGATION_TOOLS, project_messages_to_native_tool_wire

        converge_md = (RESOURCES_DIR / "converge.md").read_text(encoding="utf-8")
        hist_assistant = json.dumps({
            "calls": [{"tool": "read_file", "args": {"repo": "target", "path": "a.py", "start": 1, "end": 10}}],
            "updates": {
                "issues": [{
                    "id": "I1",
                    "status": "supported",
                    "decision": "bug",
                    "evidence": ["target:R1:1-4"],
                    "call_chain": {"edges": {"activation": {"anchor": "x"}}},
                }],
                "coverage": [{"phase": "ingress", "status": "checked", "observation": "ok", "evidence": ["target:R1:1-4"]}],
            },
        })
        hist_user_fb = json.dumps({
            "results": [{"tool": "read_file", "result": {"read_id": "target:R1", "lines": ["1 | x = 1"]}}],
            "progress_hint": "keep going",
        })
        msgs = [
            {"role": "system", "content": converge_md},
            {"role": "user", "content": '{"scope":"target_snapshot"}'},
            {"role": "assistant", "content": hist_assistant},
            {"role": "user", "content": hist_user_fb},
            {"role": "user", "content": '{"work_item":{"kind":"phase","id":"scheduling"}}'},
        ]
        projected = project_messages_to_native_tool_wire(msgs)
        # 1. System prompt no longer instructs raw monolithic JSON or nested call_chain examples
        sys_txt = projected[0]["content"]
        self.assertNotIn("Output one JSON object.", sys_txt)
        self.assertNotIn("Reply shape:", sys_txt)
        self.assertIn("Native Tool Calling Protocol", sys_txt)
        self.assertIn("anchor_line", sys_txt)
        # 2. Historical assistant message is pure OpenAI tool_calls (content=None, no call_chain nesting)
        asst_msgs = [m for m in projected if m["role"] == "assistant"]
        self.assertEqual(len(asst_msgs), 1)
        self.assertIsNone(asst_msgs[0]["content"])
        tc = asst_msgs[0]["tool_calls"]
        self.assertEqual([c["function"]["name"] for c in tc], ["read_file", "update_issue", "update_coverage"])
        self.assertNotIn("call_chain", json.loads(tc[1]["function"]["arguments"]))
        # 3. Every tool_call_id has a matching role="tool" message right after assistant
        tool_msgs = [m for m in projected if m["role"] == "tool"]
        self.assertEqual([m["tool_call_id"] for m in tool_msgs], [c["id"] for c in tc])
        # 4. Native update_issue schema itself omits nested call_chain and exposes integer anchor_line
        upd_schema = next(t["function"]["parameters"] for t in NATIVE_INVESTIGATION_TOOLS if t["function"]["name"] == "update_issue")
        self.assertNotIn("call_chain", upd_schema["properties"])
        self.assertEqual(upd_schema["properties"]["anchor_line"]["type"], "integer")




