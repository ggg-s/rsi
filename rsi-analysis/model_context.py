"""Pack source once on the wire; keep full evidence in controller state."""

import json


def compact_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def compact_messages(messages, source_budget=24000):
    """Keep coordinates for all reads, prioritizing current source within a text budget."""
    original_size = sum(len(message["content"]) for message in messages)
    stats = {"original_characters": original_size, "sent_characters": original_size}
    if not messages:
        return messages, stats
    try:
        payload = json.loads(messages[-1]["content"])
    except (ValueError, TypeError):
        return messages, stats
    if not isinstance(payload, dict) or "work_item" not in payload:
        return messages, stats

    blocks = []

    def collect(value):
        if isinstance(value, list):
            for entry in value:
                collect(entry)
        elif isinstance(value, dict):
            if {"read_id", "path", "start", "end", "lines"} <= value.keys():
                blocks.append(value)
            for entry in value.values():
                if isinstance(entry, (list, dict)):
                    collect(entry)

    # Latest tool results contain the newly requested discriminating read.
    for field in ("work_observations", "work_evidence", "work_reads", "recent_source", "shared_evidence"):
        entries = payload.get(field, [])
        collect(list(reversed(entries)) if field != "work_evidence" else entries)

    selected = {}
    remaining = source_budget
    for block in blocks:
        repo = block.get("repo", block["read_id"].partition(":")[0])
        for number, line in enumerate(block["lines"], block["start"]):
            key = (repo, block["path"], number)
            if key not in selected and len(line) <= remaining:
                selected[key] = line
                remaining -= len(line)

    files = {}
    for (repo, path, number), line in sorted(selected.items()):
        files.setdefault((repo, path), []).append(line)
    for block in blocks:
        repo = block.get("repo", block["read_id"].partition(":")[0])
        included = sum((repo, block["path"], number) in selected
                       for number in range(block["start"], block["end"] + 1))
        block.pop("lines")
        block.pop("code", None)
        block["source_text"] = ("included" if included == block["end"] - block["start"] + 1
                                else "partial" if included else "on_demand")
    payload["source_text"] = [{"repo": repo, "path": path, "lines": lines}
                              for (repo, path), lines in files.items()]
    payload["source_delivery"] = {
        "instruction": "Source text is pooled once by repo/path and numbered line. All read_id/start/end coordinates remain valid. partial/on_demand means text was omitted from this request, not absent from source. Use get_evidence for the exact missing range before deciding. Full controller evidence is unchanged.",
        "source_character_budget": source_budget,
        "included_source_characters": source_budget - remaining,
    }
    # The current payload already contains state, per-item observations and repair errors.
    # Keep previous request arguments without replaying duplicate records and source results.
    requests = []
    for message in messages[2:-1]:
        if message["role"] == "assistant":
            try:
                action = json.loads(message["content"])
            except ValueError:
                continue
            if isinstance(action, dict) and action.get("calls"):
                requests.append(action["calls"])
    if requests:
        payload["recent_requests"] = requests
    packed = [dict(message) for message in messages[:min(2, len(messages) - 1)]]
    for message in packed:
        if message["role"] == "user":
            try:
                message["content"] = compact_json(json.loads(message["content"]))
            except ValueError:
                pass
    packed.append({"role": "user", "content": compact_json(payload)})
    stats.update(sent_characters=sum(len(message["content"]) for message in packed),
                 included_source_characters=source_budget - remaining)
    return packed, stats
