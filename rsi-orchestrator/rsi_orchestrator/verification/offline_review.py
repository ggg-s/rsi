"""Audit a recorded investigation using pinned archived windows and fixed replies only.

No model client is imported or constructed. This is a record-validation replay,
not a prediction of how a model would behave under the new controller.
"""

import argparse
import gzip
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path
from rsi_orchestrator.paths_util import PROJECT_DIR, REPO_ROOT, RESOURCES_DIR

from rsi_analysis.core.convergence import (bind_issue_scope, checked_record, decode_action, evidence_context, evidence_excerpt,
                         focus_evidence, record_evidence, require_original_scope, state_summary)
from rsi_analysis.core.model_context import compact_messages
from rsi_analysis.inputs.repository import Repository, Sources


class ArchivedRepository:
    cite = Repository.cite

    def __init__(self, name, commit, windows, source_info):
        self.name, self.commit, self.source_info = name, commit, source_info
        self.windows = {row['read_id']: row for row in windows}
        self.reads = {}

    def activate(self, identifier):
        self.reads[identifier] = self.windows[identifier]


def archived_sources(archive, report):
    if archive['snapshots'] != report['snapshots']:
        raise ValueError('Source archive must match the recorded snapshot hashes')
    repos = {name: ArchivedRepository(name, commit, archive['windows'][name], report['source_inputs'][name])
             for name, commit in archive['snapshots'].items()}
    return Sources(repos['target'], repos.get('upstream'), repos.get('baseline'))


def baseline_module(revision):
    root = REPO_ROOT
    source = subprocess.check_output(
        ['git', '-C', str(root), 'show', revision + ':rsi-analysis/convergence.py'],
        text=True, encoding='utf-8', errors='replace',
    )
    namespace = {'__name__': '_recorded_convergence'}
    exec(compile(source, '<recorded convergence>', 'exec'), namespace)
    return namespace


def source_visible(payload, ref):
    lines = {int(line.partition(' | ')[0]) for block in payload['source_text']
             if block['repo'] == ref['repo'] and block['path'] == ref['path']
             for line in block['lines']}
    return all(number in lines for number in range(ref['start'], ref['end'] + 1))


def review(directory, archive_path, baseline_ref):
    def read(name):
        return json.loads((directory / name).read_text())
    report, checkpoint = read('report.json'), read('checkpoint.json')
    if checkpoint['snapshots'] != report['snapshots']:
        raise ValueError('Checkpoint and report must use the same source snapshots')
    archive_bytes = archive_path.read_bytes()
    archive = json.loads(gzip.decompress(archive_bytes))
    sources = archived_sources(archive, report)
    old = baseline_module(baseline_ref)
    before, after, records = {}, {}, []
    initial = read('pre-transport-checkpoint.json') if (directory / 'pre-transport-checkpoint.json').exists() else {'reads': {}, 'issues': {}}
    if initial.get('snapshots', report['snapshots']) != report['snapshots']:
        raise ValueError('Initial checkpoint must use the same source snapshots')
    for name, windows in initial['reads'].items():
        for rid, *_ in windows:
            sources.repositories[name].activate(rid)
    for raw in initial['issues'].values():
        before[raw['id']] = old['checked_record'](sources, raw, issue=True)
        after[raw['id']] = checked_record(sources, raw, issue=True)
    replies, invalid_replies = {}, []
    for row in map(json.loads, (directory / 'responses.jsonl').read_text().splitlines()):
        try:
            replies[row['turn']] = decode_action(row['response'])
        except (ValueError, TypeError, KeyError) as error:
            invalid_replies.append({'turn': row['turn'], 'error': str(error)})
    history = checkpoint['work_history'][-report['analysis_stats']['current_run_model_calls']:]
    for turn, work in enumerate(history, 1):
        action = replies.get(turn, {})
        for field in ('issues', 'coverage'):
            for raw in action.get('updates', {}).get(field, []):
                outcome = {'call': work['call'], 'kind': field, 'id': raw.get('id', raw.get('phase')),
                           'proposed_status': raw.get('status')}
                for name, validator, state in (('before', old['checked_record'], before), ('after', checked_record, after)):
                    try:
                        row = validator(sources, raw, issue=field == 'issues')
                        if name == 'after' and field == 'issues':
                            bind_issue_scope(row, state.get(row['id'], {}))
                    except (ValueError, TypeError, KeyError) as error:
                        outcome[name] = {'accepted': False, 'error': str(error)}
                    else:
                        outcome[name] = {'accepted': True, 'protocol_repairs': row.get('protocol_repairs', [])}
                        if field == 'issues':
                            state[row['id']] = row
                records.append(outcome)
        for rid in work.get('read_ids', []):
            sources.repositories[rid.partition(':')[0]].activate(rid)
    issues = {key: checked_record(sources, row, issue=True) for key, row in checkpoint['issues'].items()}
    scope_reviews = []
    for identifier, row in issues.items():
        try:
            require_original_scope(row)
        except ValueError as error:
            scope_reviews.append({'id': identifier, 'recorded_status': row['status'], 'error': str(error),
                                  'initial_configuration': row['initial_configuration'],
                                  'recorded_configuration': row['configuration']})
    coverage = {key: checked_record(sources, row, issue=False) for key, row in checkpoint['coverage'].items()}
    shared = evidence_context(sources, issues, coverage, checkpoint['evidence_history'])
    context_cases = []
    for identifier, selected in issues.items():
        focus = {'kind': 'issue', 'id': identifier}
        payload = {**state_summary(issues, coverage), **shared, 'work_item': focus,
                   'work_observations': checkpoint['observations'].get('issue:' + identifier, []),
                   'recent_source': [evidence_excerpt(sources, rid, window['start'], window['end'])
                                     for name, repo in sources.repositories.items() if name != 'baseline'
                                     for rid, window in repo.reads.items()],
                   'work_evidence': [evidence_excerpt(sources, ref['read_id'], ref['start'], ref['end'])
                                     for ref in record_evidence(selected)],
                   'counter_evidence': [evidence_excerpt(sources, ref['read_id'], ref['start'], ref['end'])
                                        for ref in selected.get('countercheck', {}).get('evidence', [])]}
        payload.update(focus_evidence(sources, focus, selected, checkpoint['work_history'], shared['shared_evidence']))
        packed, stats = compact_messages([{'role': 'system', 'content': ''}, {'role': 'user', 'content': '{}'},
                                     {'role': 'user', 'content': json.dumps(payload)}])
        delivered = json.loads(packed[-1]['content'])
        context_cases.append({'id': identifier,
            'source_character_budget': delivered['source_delivery']['source_character_budget'],
            'included_source_characters': stats['included_source_characters'],
            'all_archived_current_windows_visible': all(source_visible(delivered, dict(window, repo=name))
                for name, repo in sources.repositories.items() if name != 'baseline' for window in repo.reads.values()),
            'requested': [
            {'read_id': ref['read_id'], 'visible': source_visible(delivered, ref)} for ref in payload['requested_evidence']],
            'cross_item_updates': [{'read_id': ref['read_id'], 'visible': source_visible(delivered, ref)}
                                   for ref in payload['evidence_updates']]})
    assessments = [row for row in history if row['mode'] == 'assess']
    missing = [row['call'] for row in assessments if not any(
        update['id'] == row['id'] and update['kind'] == ('issues' if row['kind'] == 'issue' else 'coverage')
        for update in row['updated'])]
    accepted_terminals = []
    for row in after.values():
        try:
            require_original_scope(row)
        except ValueError:
            continue
        if row['status'] in ('refuted', 'supported'):
            accepted_terminals.append(row['id'])
    return {'mode': 'offline_fixed_reply_record_validation', 'model_requests': 0,
            'baseline_ref': baseline_ref, 'snapshots': archive['snapshots'],
            'invalid_replies': invalid_replies, 'checkpoint_scope_reviews': scope_reviews,
            'archive_sha256': hashlib.sha256(archive_bytes).hexdigest(),
            'observed_assessments': len(assessments), 'assessments_without_assigned_update': missing,
            'validation_error_counts_before': dict(Counter(row['before']['error'] for row in records if not row['before']['accepted'])),
            'validation_error_counts_after': dict(Counter(row['after']['error'] for row in records if not row['after']['accepted'])),
            'terminal_issues_before': [row['id'] for row in before.values() if row['status'] in ('refuted', 'supported')],
            'terminal_issues_after': accepted_terminals,
            'changed_acceptance': [row for row in records if row['before']['accepted'] != row['after']['accepted']],
            'checkpoint_context_reconstruction': context_cases,
            'limitations': ['Fixed recorded replies do not simulate new model decisions or prove future blind-run performance.',
                            'Only record validation is replayed; new work-item scheduling and assessment requirements are tested separately.',
                            'Context cases reconstruct the final checkpoint; historical complete wire messages were not recorded.',
                            'No pending hypothesis is automatically promoted based on source patterns or issue names.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--baseline-ref', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = review(args.directory, args.archive or args.directory / 'source_windows.json.gz', args.baseline_ref)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({key: result[key] for key in ('model_requests', 'observed_assessments', 'terminal_issues_before', 'terminal_issues_after')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
