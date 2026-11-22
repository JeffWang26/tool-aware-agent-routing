"""Review the two saved offline exploratory studies; no refitting or API access."""
import csv
import json
from pathlib import Path
import numpy as np
from .common import read_jsonl, write_json
from .experiment import split_indices
from .experiment import bootstrap_weights
from .exploration import folds, paired_stats


def main():
    root=Path('artifacts');out=root/'exploration_comparison';out.mkdir(exist_ok=True)
    tasks=read_jsonl('data/tasks.jsonl');tr,va,te,g=split_indices(tasks,42)
    labels={r['id']:r for r in read_jsonl(root/'results/tol_0.01/labels.jsonl')}
    y=np.array([[labels[tasks[i]['id']][r+'_success'] for r in ['small','large']] for i in te])
    cost=np.array([[labels[tasks[i]['id']][r+'_cost'] for r in ['small','large']] for i in te])
    weights=bootstrap_weights(g[te],10000,42)
    stats=[];all_rows={};fold_summary=[]
    for k,(a,b) in enumerate(folds(g[tr])):
        ids=[tasks[tr[i]]['id'] for i in b];live=[i for i in ids if i.startswith('live_')]
        fold_summary.append({'fold':k,'held_n':len(ids),'held_live_n':len(live),'held_old_n':len(ids)-len(live),
              'live_small_accuracy':sum(labels[i]['small_success'] for i in live)/len(live) if live else None})
    write_json(out/'fold_domain_diagnostics.json',fold_summary)
    for study in ['exploration','exploration_live']:
        path=root/study
        summary=list(csv.DictReader((path/'summary.csv').open()))
        all_rows[study]={r['method']:r for r in summary if r['evaluation']=='test'}
        decisions=read_jsonl(path/'test_decisions.jsonl')
        look={(r['id'],r['method']):r for r in decisions}
        methods=[m for m in all_rows[study] if not m.startswith(('original_','always_'))]
        for name in methods:
            pick=np.array([look[tasks[i]['id'],name]['large'] for i in te])
            r={'study':study,'candidate':name,'baseline':'always_large',
               **paired_stats(pick,np.ones(len(te),bool),y,cost,weights,.05/(2*66))}
            r['pairwise_noninferior_1pp']=r['accuracy_lower_one_sided95']>-.01
            r['pairwise_lower_cost']=r['cost_upper_one_sided95_usd']<0
            r['simultaneous_pass']=r['accuracy_lower_familywise']>-.01 and r['cost_upper_familywise_usd']<0
            stats.append(r)
    write_json(out/'comparisons_vs_large.json',stats)
    chosen=['always_large','original_tool_b','tool_lr_raw_b','tool_lr_cal_b','tool_hgb_raw_a',
            'tool_hgb_cal_a','tool_hgb_cal_b','tool_gain_ridge_b','tool_gain_hgb_b','tool_joint_hgb_b',
            'extended_lr_cal_a','extended_hgb_cal_a']
    lines=['# Exploratory Routing Study: Combined Analysis','',
      'No stable, substantial routing advantage simultaneously meeting accuracy noninferiority and lower cost survived conservative multiple-comparison checks. Model family, calibration, and direct gain prediction were evaluated without any model API calls.',
      'The original study, mixed-data calibration study, and Live-only calibration study are retained. Both extensions are exploratory. The table uses fixed representative configurations, not a test-selected confirmatory winner.','',
      '## Experiments completed','',
      '- Three feature sets: query, tool, and extended.',
      '- Logistic regression and fixed shallow HGB, each with raw/calibrated probabilities and A/B rules.',
      '- Direct signed-gain Ridge/HGB and four-state joint HGB.',
      '- Round 1: 33 configurations; calibrators use nested group OOF predictions from mixed old/Live training tasks.',
      '- Round 2: 33 configurations; base models still use all training tasks, but calibrators use Live training OOF predictions only. Raw and direct-gain configurations are repeated controls, so these are not 66 independent model families.',
      '- Thresholds use group OOF predictions for the 982 Live training tasks. External validation (130 tasks) and test (197 tasks) are evaluation only. Selection using all 1,982 OOF training tasks is a saved sensitivity check.',
      '- Always Small/Large are explicit candidates. Threshold selection and fallback changed from the original protocol, so new/old differences cannot be attributed solely to model family.',
      '- Each round has 41 paired comparisons with 10,000 tool-group bootstrap draws, holding fitted models fixed. Retraining uncertainty is excluded. Costs estimate active compute, not total invoices.','',
      '## Representative test results','',
      '|Configuration|Mixed calibration: accuracy / saving|Live calibration: accuracy / saving|','|---|---|---|']
    for name in chosen:
        cells=[]
        for study in all_rows:
            r=all_rows[study][name];cells.append(f"{float(r['accuracy']):.2%} / {float(r['saving_vs_large']):.2%}")
        lines.append('|'+name+'|'+'|'.join(cells)+'|')
    lines +=['','## Interpretation','',
      '1. Nonlinearity did not consistently win. Tool-HGB raw B selected the Always Large fallback. Tool-HGB raw A achieved 74.11% accuracy and 2.48% savings, a small tradeoff.',
      '2. Mixed-calibrated tool-HGB A achieved 74.62% accuracy and 1.54% savings. Its comparison with query-HGB A (Always Large) showed an unadjusted positive signal, but simultaneous bounds did not pass, and Live-only calibration did not reproduce the saving. This configuration cannot establish the hypothesis by itself.',
      '3. Mixed-calibrated tool-HGB B achieved 74.11% accuracy and 5.74% savings. Its one fewer correct answer did not establish one-percentage-point noninferiority. A feasible point estimate does not establish statistical noninferiority.',
      '4. Direct gain-HGB achieved 73.10% accuracy and 2.52% savings; joint-HGB achieved 74.11% and 3.09%. Neither consistently improved on the controlled LR baseline.',
      '5. On 1,000 old training tasks, small/large accuracy was 87.5%/93.7%. On 982 Live training tasks, it was 63.24%/75.97%. Mixed calibration worsened tool-LR test Brier from 0.2358 to 0.2486.',
      '6. Live-only calibration improved the HGB small-model mean probability from 70.37% to 62.98% (observed: 59.90%) and Brier from 0.2483 to 0.2381. AUC remained 0.591, so better average calibration did not create better ranking.',
      '7. Live-only LR calibration learned negative slopes: -0.419 for small and -0.635 for large. Small-model test AUC reversed from 0.625 to 0.375 and Brier worsened to 0.2604. This diagnoses unstable OOF scores and cross-group generalization; it must not be hidden by selecting a favorable calibration method after testing.','',
      '## Tool-group concentration is a major limitation','',
      'One training connected component contains 826 tasks, including 824 Live tasks: 83.91% of Live training data. Group isolation prevents distributing it across folds. The five held-out folds contain 826, 433, 241, 241, and 241 tasks. The second fold has no Live tasks; the others are also domain-imbalanced.',
      'Most Live OOF predictions therefore come from a model trained on only the other 158 Live training tasks, whereas the final model sees all 982. The calibrator can encounter a score distribution different from that of the final model. Increasing router complexity or changing random seeds cannot by itself fix this structural limitation.','',
      '## Hypothesis assessment','',
      '- Small/large accuracy-cost tradeoff: supported.',
      '- Tool features improve deployment tradeoffs: limited local signals, without robust confirmatory support.',
      '- B generally outperforms A: not supported. Larger savings often accompany accuracy loss, and strict constraints frequently select Always Large.',
      '- Equal accuracy on this test set does not establish population equivalence. A degenerate bootstrap interval from zero observed differences cannot exclude risks in unobserved tool types.',
      '- No comparison passed each round\'s conservative simultaneous bounds. This was not a confirmatory preregistered noninferiority trial.','',
      '## Recommended next steps','',
      'Keep the original experiment as the primary study and use these extensions as robustness and failure-mechanism analysis. More near-duplicate tasks would not resolve the group-concentration problem.',
      'Further research needs a justified tool-family definition, a fixed deduplication protocol, more independent Live tool groups, and a new uninspected test set. Do not split the large connected component simply to improve cross-validation scores.',
      'A new protocol could prespecify monotonic calibration, group-robust learning, or semantic representations, while giving query-only a fair text representation. No embedding model was downloaded or semantic feature evaluated in this extension.','',
      '## Files and reproduction','',
      '- artifacts/exploration/report.md: mixed calibration. The readable code_snapshot.py is an English presentation copy; code_snapshot.original.py.gz preserves the exact source bytes referenced by plan.json.',
      '- artifacts/exploration_live/report.md: Live-only calibration, the default exploration scheme.',
      '- calibration.csv, selections.json, folds.json, random_matched.json, paired_comparisons.json, and routers.joblib support review.',
      '- comparisons_vs_large.json contains paired intervals and conservative simultaneous bounds for 66 configurations against Always Large; fold_domain_diagnostics.json records fold composition.',
      '- localization_audit.json records the English localization and verifies unchanged data, numerical results, fitted models, and historical source provenance.','']
    (out/'analysis.md').write_text('\n'.join(lines),encoding='utf-8')
    clean_plots(all_rows, root, out)
    print(json.dumps({'out':str(out),'comparisons_vs_large':len(stats),
        'simultaneous_pass':sum(r['simultaneous_pass'] for r in stats),'paid_calls':0},ensure_ascii=False,indent=2))


def clean_plots(all_rows, root, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes=plt.subplots(1,2,figsize=(12,5),sharey=True)
    for ax,(study,records) in zip(axes,all_rows.items()):
        for family,color in [('query','tab:blue'),('tool','tab:orange'),('extended','tab:green')]:
            rows=[r for n,r in records.items() if n.startswith(family+'_')]
            ax.scatter([1000*float(r['avg_cost_usd']) for r in rows],
                       [100*float(r['accuracy']) for r in rows],label=family,color=color,alpha=.7,s=25)
        for name,label,offset in [('always_small','Always Small',(8,8)),
                                  ('always_large','Always Large',(-90,15)),
                                  ('original_tool_b','Original Tool B',(-65,-18))]:
            r=records[name];point=(1000*float(r['avg_cost_usd']),100*float(r['accuracy']))
            ax.scatter(*point,marker='x',color='black',s=45)
            ax.annotate(label,point,xytext=offset,textcoords='offset points',fontsize=8)
        ax.set_xlim(.4,2.4);ax.set_ylim(58,77)
        ax.set_xlabel('Estimated active USD / 1000 tasks')
        ax.set_title('Mixed-data calibration' if study=='exploration' else 'Live-only calibration')
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Test accuracy (%)');axes[0].legend(loc='lower right',fontsize=8)
    fig.suptitle('Exploratory study: previously inspected test set',fontsize=12)
    fig.tight_layout();fig.savefig(out/'tradeoff_comparison.png',dpi=180);plt.close(fig)

if __name__=='__main__':main()
