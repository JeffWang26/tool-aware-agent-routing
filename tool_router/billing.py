"""Summarize an exported service ledger; this is not a Modal invoice."""
from pathlib import Path
from .common import read_jsonl
from .provider import compute_rate


def summarize(directory, config, invoice_usd=None):
    directory = Path(directory)
    if directory.is_file():
        raise ValueError(f'{directory} is a file, not a directory. Preserve it under another name, create the directory with mkdir -p, then export Modal logs again.')
    paths = list(directory.rglob('*.jsonl'))
    if not paths:
        raise ValueError('No ledger files: export tool-router-v2-ledger first')
    containers = []
    for path in paths:
        events = read_jsonl(path)
        if not events:
            continue
        done = [e for e in events if e['event']=='request_end']
        ready = next((e for e in events if e['event']=='ready'),None)
        exit_event = next((e for e in events if e['event']=='container_exit'),None)
        active = sum(e['active_seconds'] for e in done)
        lifetime = exit_event['observed_lifetime_seconds'] if exit_event else None
        containers.append({'container_id':events[0]['container_id'],'model':events[0]['model'],
            'successful_requests':len(done),'failed_requests':sum(e['event']=='request_error' for e in events),
            'active_seconds':active,'startup_seconds':ready['startup_seconds'] if ready else None,
            'observed_lifetime_seconds':lifetime,
            'other_seconds_including_startup_idle_failures_logging':max(0,lifetime-active) if lifetime is not None else None,
            'observed_lifetime_cost_estimate_usd':lifetime*compute_rate(config['billing']) if lifetime is not None else None,
            'lifecycle_complete':exit_event is not None})
    return {'containers':containers,'active_cost_estimate_usd':sum(c['active_seconds'] for c in containers)*compute_rate(config['billing']),
            'observed_lifetime_cost_estimate_usd':sum(c['observed_lifetime_cost_estimate_usd'] or 0 for c in containers),
            'incomplete_containers':sum(not c['lifecycle_complete'] for c in containers),
            'actual_invoice_usd_user_supplied':invoice_usd,
            'note':'Lifetime telemetry may miss allocation/image loading or forced termination. CPU/memory usage may differ from reservation. Storage/network and failed containers may be omitted. Compare with Modal billing; these are estimates.'}
