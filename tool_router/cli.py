import argparse
import json
from pathlib import Path
from collections import Counter

from .common import load_config, read_jsonl, digest, write_json


def registered(config):
    registration = json.loads(Path('preregistration.json').read_text())
    if registration['config_sha256'] != digest(config) or registration['tasks_sha256'] != digest(read_jsonl('data/tasks.jsonl')):
        raise ValueError('Configuration/data changed after registration; create a separate study directory')
    if registration['pilot_sha256'] != digest(sorted(json.loads(Path('data/pilot_ids.json').read_text()))):
        raise ValueError('Frozen pilot IDs changed')
    return registration


def main():
    parser = argparse.ArgumentParser(description='Modal Qwen 3B/32B single-pair routing study')
    parser.add_argument('--config', default='config.json')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('prepare', help='Validate bundled data/checker and freeze the study; no GPU')
    sub.add_parser('doctor', help='Validate local model/deployment settings; no GPU')
    p = sub.add_parser('preflight'); p.add_argument('--budget-usd', type=float, default=2.)
    p = sub.add_parser('collect'); p.add_argument('--pilot', action='store_true'); p.add_argument('--budget-usd', type=float, required=True)
    sub.add_parser('pilot', help='Grade the fixed 200 training pairs only')
    sub.add_parser('plan', help='Show remaining requests and active-compute reservation')
    sub.add_parser('experiment', help='Run the pre-registered four accuracy tolerances offline')
    p = sub.add_parser('compare-knn', help='Compare kNN with the primary routers offline')
    p.add_argument('--out', default='artifacts/knn_comparison')
    p = sub.add_parser('compare-routerbench', help='Compare kNN, MLP, Zero Router and a schema cascade offline')
    p.add_argument('--out', help='Output directory for the comparison')
    p.add_argument('--all-tolerances', action='store_true', help='Run every registered accuracy tolerance')
    p = sub.add_parser('explore', help='Offline exploratory routers; no paid API calls'); p.add_argument('--out', default='artifacts/exploration_live'); p.add_argument('--bootstrap', type=int, default=10000); p.add_argument('--calibration-scope', choices=['mixed','live'], default='live')
    p = sub.add_parser('costs'); p.add_argument('--ledger-dir', default='artifacts/ledger'); p.add_argument('--invoice-usd', type=float)
    p = sub.add_parser('route'); p.add_argument('--task', default='examples/task.json'); p.add_argument('--method', default='extended_b')
    p.add_argument('--execute', action='store_true'); p.add_argument('--budget-usd', type=float, default=1.)
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        if args.command == 'doctor':
            import importlib.metadata
            result = {'modal_version': importlib.metadata.version('modal'), 'provider': config['provider'],
                      'models': {r: config[r] for r in ('small', 'large')},
                      'note': 'Local validation only. Run modal token info to check authentication.'}
        elif args.command == 'prepare':
            from .collect import official_checker
            from .experiment import split_indices
            tasks = read_jsonl('data/tasks.jsonl')
            manifest = json.loads(Path('data/manifest.json').read_text())
            official_checker(manifest)
            split_indices(tasks, config['seed'])  # Reject train/holdout tool-family leakage.
            pilot_ids = set(json.loads(Path('data/pilot_ids.json').read_text()))
            if len(pilot_ids) != 200 or any(t['split'] != 'train' for t in tasks if t['id'] in pilot_ids):
                raise ValueError('Pilot must contain 200 unique training tasks')
            result = {'config_sha256': digest(config), 'tasks_sha256': digest(tasks),
                      'pair': [config[r]['model'] for r in ('small', 'large')],
                      'primary_tolerance': .01, 'sensitivity_tolerances': [0, .005, .01, .02],
                      'splits': dict(Counter(t['split'] for t in tasks)), 'pilot_n': 200,
                      'pilot_sha256': digest(sorted(pilot_ids)),
                      'primary_cost': 'active inference resource estimate; excludes startup, idle, failures, storage',
                      'inference': 'Single-turn tool generation; tools never executed',
                      'holdout': 'Frozen Live tasks inherited without old model outputs. Exploratory study; prior model selection disclosed.'}
            if Path('preregistration.json').exists() and json.loads(Path('preregistration.json').read_text()) != result:
                raise ValueError('Registration changed; use a new study directory')
            write_json('preregistration.json', result)
        else:
            registration = registered(config)
            if args.command == 'preflight':
                from .checks import preflight
                result = preflight(config, 'artifacts/preflight', args.budget_usd)
                if not result['passed']:
                    print(json.dumps(result, ensure_ascii=False, indent=2)); parser.exit(3, 'Preflight failed: inspect artifacts/preflight/results.json. Do not start bulk collection.\n')
            elif args.command == 'collect':
                from .collect import collect
                from .checks import preflight
                # Saved successful checks are reused; this makes no extra paid call on resume.
                report_path = Path('artifacts/preflight/summary.json')
                if not report_path.exists() or not json.loads(report_path.read_text())['passed']:
                    raise ValueError('Run preflight successfully before collection')
                preflight(config, 'artifacts/preflight', 2.)  # Fingerprint integrity check.
                ids = set(json.loads(Path('data/pilot_ids.json').read_text())) if args.pilot else None
                result = collect('data/tasks.jsonl', config, 'artifacts/run', args.budget_usd, task_ids=ids)
                if result['errors']:
                    print(json.dumps(result, ensure_ascii=False, indent=2)); parser.exit(3, 'Stopped after provider error. Inspect logs and Modal billing before retrying.\n')
            elif args.command == 'pilot':
                from .collect import paired_rows
                ids = set(json.loads(Path('data/pilot_ids.json').read_text()))
                rows = paired_rows('data/tasks.jsonl', 'artifacts/run/observations.jsonl', allow_partial=True, train_only=True)
                rows = [r for r in rows if r['task']['id'] in ids]
                if len(rows) != 200:
                    raise ValueError(f'Pilot incomplete: {len(rows)}/200 paired tasks')
                # Audit only the fixed pilot even if additional training records were collected.
                result = {'n': len(rows), 'models': {}, 'outcomes': {}}
                for role in ('small', 'large'):
                    result['models'][role] = {'accuracy': sum(r[role]['success'] for r in rows)/len(rows),
                        'active_usd_per_1000': 1000*sum(r[role]['cost_usd'] for r in rows)/len(rows),
                        'truncated': sum(r[role]['finish_reason'] == 'length' for r in rows),
                        'parse_errors': sum(bool(r[role]['parse_error']) for r in rows)}
                for a in (0, 1):
                    for b in (0, 1):
                        result['outcomes'][f'small_{a}_large_{b}'] = sum(r['small']['success']==a and r['large']['success']==b for r in rows)
                result['remaining_active_cost_extrapolation_usd'] = sum(result['models'][r]['active_usd_per_1000']/1000 for r in ('small','large')) * (2309-200)
                result['note'] = 'Pilot extrapolation only; excludes cold starts, idle, failures, storage. Difference in accuracy alone does not prove routing works.'
                write_json('artifacts/pilot.json', result)
            elif args.command == 'plan':
                from .provider import model_settings, reserve_cost
                tasks = read_jsonl('data/tasks.jsonl')
                path = Path('artifacts/run/observations.jsonl')
                done = {(r['id'],r['role']) for r in read_jsonl(path)} if path.exists() else set()
                remaining = [(t,r) for r in ('small','large') for t in tasks if (t['id'],r) not in done]
                result = {'tasks':len(tasks), 'remaining_requests':len(remaining),
                          'active_timeout_reservation_usd':sum(reserve_cost(t,model_settings(config,r),config['max_completion_tokens']) for t,r in remaining),
                          'note':'Worst-case active request reservation; not a forecast or Modal account spending cap. Use pilot for a rough forecast.'}
            elif args.command == 'explore':
                from .exploration import run
                if args.bootstrap < 1000:
                    raise ValueError('Use at least 1000 bootstrap replicates')
                result = run(config, args.out, args.bootstrap, args.calibration_scope)
            elif args.command == 'costs':
                from .billing import summarize
                result = summarize(args.ledger_dir, config, args.invoice_usd)
                write_json('artifacts/cost_summary.json', result)
            elif args.command in ('experiment', 'compare-knn', 'compare-routerbench'):
                from .collect import paired_rows
                from .experiment import run_experiment
                meta = json.loads(Path('artifacts/run/collection.json').read_text())
                if meta['config'] != config:
                    raise ValueError('Collected model/config mismatch')
                rows = paired_rows('data/tasks.jsonl','artifacts/run/observations.jsonl')
                if args.command != 'experiment':
                    default_out = ('artifacts/routerbench_full' if getattr(args, 'all_tolerances', False)
                                   else 'artifacts/routerbench_comparison')
                    out = Path(args.out or default_out).resolve()
                    if out.is_relative_to(Path('artifacts/results').resolve()):
                        raise ValueError('Choose a separate output directory for exploratory comparison')
                    comparison_config = dict(config, accuracy_tolerance=.01)
                    if args.command == 'compare-knn':
                        result = run_experiment(rows, comparison_config, out, include_knn=True)
                    else:
                        from .routerbench import run_comparison, run_study
                        if args.all_tolerances:
                            result = run_study(rows, config, out, registration['sensitivity_tolerances'])
                        else:
                            result = run_comparison(rows, comparison_config, out)
                else:
                    result = {}
                    for tolerance in [0, .005, .01, .02]:
                        cfg = dict(config, accuracy_tolerance=tolerance)
                        name = f'tol_{tolerance:g}'
                        result[name] = run_experiment(rows,cfg,Path('artifacts/results')/name)
                    write_json('artifacts/results/study.json', {'primary':'tol_0.01','billing_basis':config['billing']['basis'],'runs':result})
            else:
                from .experiment import route
                task = json.loads(Path(args.task).read_text())
                result = route('artifacts/results/tol_0.01/routers.joblib',task,args.method)
                if args.execute:
                    from .provider import model_settings,reserve_cost,call_model,make_client
                    settings = model_settings(config,result['role'])
                    if reserve_cost(task,settings,config['max_completion_tokens']) > args.budget_usd:
                        raise ValueError('Active compute reservation exceeds budget')
                    result['response'] = call_model(make_client(config),task,settings,config['max_completion_tokens'])
        print(json.dumps(result,ensure_ascii=False,indent=2))
    except Exception as exc:
        parser.exit(2,f'{type(exc).__name__}: {exc}\nInspect saved outputs before retrying any paid call.\n')
