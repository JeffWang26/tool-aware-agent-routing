"""Offline, explicitly exploratory router study. Never imports a cloud client."""
import csv
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from .common import digest, write_json, write_jsonl
from .collect import paired_rows
from .experiment import split_indices, metrics, predictions as original_predictions
from .features_v2 import extended_features, EXTENDED_FEATURES

FAMILIES = {'query': [0], 'tool': list(range(5)), 'extended': list(range(14))}


def classifier(x, y, kind):
    if len(np.unique(y)) == 1:
        return DummyClassifier(strategy='constant', constant=int(y[0])).fit(x, y)
    if kind == 'lr':
        model = make_pipeline(FunctionTransformer(np.log1p), StandardScaler(),
                              LogisticRegression(C=1., max_iter=2000, random_state=42))
    else:
        model = HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=7, max_depth=3,
                    min_samples_leaf=30, l2_regularization=5., learning_rate=.05,
                    early_stopping=False, random_state=42)
    return model.fit(x, y)


def probabilities(model, x, count=2):
    out = np.zeros((len(x), count))
    for i, c in enumerate(model.classes_):
        out[:, int(c)] = model.predict_proba(x)[:, i]
    return out


def folds(groups, n=5):
    return list(GroupKFold(n_splits=min(n, len(np.unique(groups)))).split(np.arange(len(groups)), groups=groups))


def fit_pair(x, y, kind):
    return [classifier(x, y[:, r], kind) for r in (0, 1)]


def pair_predict(models, x):
    return np.column_stack([probabilities(m, x)[:, 1] for m in models])


def logit(p):
    p = np.clip(p, 1e-5, 1-1e-5)
    return np.log(p/(1-p)).reshape(-1, 1)


def fit_calibrators(pred, y):
    # Calibration is learned only from group-held-out predictions.
    out = []
    for r in (0, 1):
        if len(np.unique(y[:, r])) == 1:
            m = DummyClassifier(strategy='constant', constant=int(y[0, r])).fit(logit(pred[:, r]), y[:, r])
        else:
            m = LogisticRegression(C=1., max_iter=2000, random_state=42).fit(logit(pred[:, r]), y[:, r])
        out.append(m)
    return out


def calibrate(models, pred):
    return np.column_stack([probabilities(m, logit(pred[:, r]))[:, 1] for r, m in enumerate(models)])


def nested_pair_predictions(x, y, groups, targets, kind, calibration_mask=None):
    """Outer OOF prediction; each outer calibrator uses INNER group OOF scores."""
    if calibration_mask is None:
        calibration_mask = np.ones(len(y), dtype=bool)
    raw, calibrated = np.zeros_like(y, dtype=float), np.zeros_like(y, dtype=float)
    for train, held in folds(groups):
        inner = np.zeros((len(train), 2))
        for it, iv in folds(groups[train], 4):
            inner[iv] = pair_predict(fit_pair(x[train[it]], y[train[it]], kind), x[train[iv]])
        models = fit_pair(x[train], y[train], kind)
        raw[held] = pair_predict(models, x[held])
        calibrated[held] = calibrate(fit_calibrators(inner[calibration_mask[train]], y[train][calibration_mask[train]]), raw[held])
    models = fit_pair(x, y, kind)
    calibrators = fit_calibrators(raw[calibration_mask], y[calibration_mask])
    predictions = {'oof': raw, **{k: pair_predict(models, v) for k, v in targets.items()}}
    calibrated_predictions = {'oof': calibrated, **{k: calibrate(calibrators, v) for k, v in predictions.items() if k!='oof'}}
    return predictions, calibrated_predictions, {'models': models, 'calibrators': calibrators}


def fit_cost(x, costs):
    return [make_pipeline(FunctionTransformer(np.log1p), StandardScaler(), Ridge(alpha=10.))
            .fit(x, np.log(np.maximum(costs[:, r], 1e-12))) for r in (0, 1)]


def cost_predict(models, x):
    return np.column_stack([np.exp(np.clip(m.predict(x), -30, 10)) for m in models])


def cost_predictions(x, costs, groups, targets):
    oof = np.zeros_like(costs)
    for tr, va in folds(groups):
        oof[va] = cost_predict(fit_cost(x[tr], costs[tr]), x[va])
    model = fit_cost(x, costs)
    return {'oof': oof, **{k: cost_predict(model, v) for k, v in targets.items()}}, model


def signed_gain(y):
    return y[:, 1].astype(float)-y[:, 0]


def joint_gain(model, x):
    # Joint label = 2*y_small+y_large. Class 01 helps; class 10 harms.
    q = probabilities(model, x, 4)
    return q[:, 1]-q[:, 2]


def gain_model(x, y, kind):
    if kind == 'joint_hgb':
        return classifier(x, 2*y[:, 0]+y[:, 1], 'hgb')
    if kind == 'gain_ridge':
        m = make_pipeline(FunctionTransformer(np.log1p), StandardScaler(), Ridge(alpha=10.))
    else:
        m = HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=7, max_depth=3,
                 min_samples_leaf=30, l2_regularization=5., learning_rate=.05,
                 early_stopping=False, random_state=42)
    return m.fit(x, signed_gain(y))


def gain_predict(model, x, kind):
    return joint_gain(model, x) if kind=='joint_hgb' else np.clip(model.predict(x), -1, 1)


def gain_predictions(x, y, groups, targets, kind):
    oof = np.zeros(len(x))
    for tr, va in folds(groups):
        oof[va] = gain_predict(gain_model(x[tr], y[tr], kind), x[va], kind)
    model = gain_model(x, y, kind)
    return {'oof': oof, **{k: gain_predict(model, v, kind) for k, v in targets.items()}}, model


def choices(score, costs, strategy, parameter, constant=None):
    if constant is not None:
        return np.full(len(score), constant, dtype=bool)
    if strategy == 'a':
        return score[:, 0] < parameter
    gain = score[:, 1]-score[:, 0] if score.ndim==2 else score
    return gain > parameter*(costs[:, 1]-costs[:, 0])


def select(score, pred_cost, y, observed_cost, strategy, selection_mask, tolerance=.01):
    scale = max(np.abs(observed_cost[selection_mask, 1]-observed_cost[selection_mask, 0]).mean(), 1e-9)
    grid = np.r_[-.01, np.linspace(0, 1, 51), 1.01] if strategy=='a' else np.r_[0., np.geomspace(.001,1000,61)/scale]
    target = float(y[selection_mask, 1].mean()-tolerance)
    candidates = []
    for parameter, constant in [(0.,False),(0.,True)]+[(float(v),None) for v in grid]:
        pick = choices(score, pred_cost, strategy, parameter, constant)
        m = metrics(pick[selection_mask], y[selection_mask], observed_cost[selection_mask])
        candidates.append({'parameter':parameter,'constant':constant,**m})
    feasible = [m for m in candidates if m['accuracy']>=target-1e-12]
    # Always-large is an explicit candidate, so a feasible fallback always exists.
    selected = min(feasible, key=lambda m:(m['avg_cost_usd'],-m['accuracy'],m['parameter']))
    return {**selected,'accuracy_target':target,'selection_n':int(selection_mask.sum())}


def bootstrap_weights(groups, repetitions=10000, seed=42):
    unique, inverse = np.unique(groups, return_inverse=True)
    counts = np.random.default_rng(seed).multinomial(len(unique), np.full(len(unique), 1/len(unique)), size=repetitions)
    return counts[:, inverse].astype(float)


def paired_stats(a, b, y, costs, weights, alpha=.05):
    idx = np.arange(len(a)); a=a.astype(int);b=b.astype(int)
    da=y[idx,a]-y[idx,b];dc=costs[idx,a]-costs[idx,b]
    ba=weights@da/weights.sum(axis=1);bc=weights@dc/weights.sum(axis=1)
    return {'accuracy_difference':float(da.mean()),'accuracy_ci95':np.quantile(ba,[.025,.975]).tolist(),
            'cost_difference_usd':float(dc.mean()),'cost_ci95_usd':np.quantile(bc,[.025,.975]).tolist(),
            'accuracy_lower_one_sided95':float(np.quantile(ba,.05)),
            'cost_upper_one_sided95_usd':float(np.quantile(bc,.95)),
            'accuracy_lower_familywise':float(np.quantile(ba,alpha)),
            'cost_upper_familywise_usd':float(np.quantile(bc,1-alpha))}


def csv_file(path, records):
    if not records:return
    with Path(path).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)


def run(config, out='artifacts/exploration_live', repetitions=10000, calibration_scope='live'):
    with threadpool_limits(limits=2):
        return _run(config, out, repetitions, calibration_scope)


def _run(config, out, repetitions, calibration_scope):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    task_path=Path('data/tasks.jsonl');obs_path=Path('artifacts/run/observations.jsonl')
    import hashlib
    tasks_raw = __import__('tool_router.common',fromlist=['read_jsonl']).read_jsonl(task_path)
    plan={'status':'EXPLORATORY: original test already inspected before this extension',
          'config':config,'tasks_sha256':digest(tasks_raw),'observations_sha256':hashlib.sha256(obs_path.read_bytes()).hexdigest(),
          'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          'selection':'Five-fold group OOF on original training set; primary thresholds use 982 Live training tasks; all-1982 sensitivity also saved. External validation/test never select methods or thresholds.',
          'calibration_scope':calibration_scope,
          'calibration':'Nested four-fold group OOF within each outer training fold, then sigmoid/logit calibration; final calibrator fits full-training group OOF scores.',
          'families':FAMILIES,'pair_models':['lr_raw','lr_cal','hgb_raw','hgb_cal'],
          'gain_models':['gain_ridge','gain_hgb','joint_hgb'],
          'tolerance':.01,'bootstrap_repetitions':repetitions,
          'fixed_hgb':{'iterations':80,'max_leaf_nodes':7,'max_depth':3,'min_samples_leaf':30,'l2':5,'learning_rate':.05,'early_stopping':False},
          'seed':42,'no_cloud_calls':True,'versions':{'python':platform.python_version(),'sklearn':sklearn.__version__}}
    plan_path=out/'plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text())!=plan:
        raise ValueError('Exploration protocol/code/data changed; use a new --out directory')
    write_json(plan_path,plan)  # Written before fitting or evaluating any new router.
    meta=json.loads(obs_path.with_name('collection.json').read_text())
    if meta['config']!=config:raise ValueError('Collected configuration mismatch')
    rows=paired_rows(task_path,obs_path)
    tasks=[r['task'] for r in rows]
    tr,va,te,all_groups=split_indices(tasks,config['seed'])
    x=np.array([extended_features(t) for t in tasks],float)
    y=np.array([[r[role]['success'] for role in ('small','large')] for r in rows],int)
    costs=np.array([[r[role]['cost_usd'] for role in ('small','large')] for r in rows])
    indices={'oof':tr,'validation':va,'test':te}
    live=np.array([tasks[i]['id'].startswith('live_') for i in tr])
    masks={'live':live,'all':np.ones(len(tr),dtype=bool)}
    write_json(out/'folds.json',[{'train_ids':[tasks[tr[i]]['id'] for i in a],'held_ids':[tasks[tr[i]]['id'] for i in b]} for a,b in folds(all_groups[tr])])
    picks={domain:{'always_small':np.zeros(len(idx),bool),'always_large':np.ones(len(idx),bool)} for domain,idx in indices.items()}
    selections={};models={};diagnostics=[];sensitivity=[]
    saved_arrays={};learning_diagnostics=[]

    def save_method(name, score, cp, strategy, fitted):
        selections[name]={}
        for scope,mask in masks.items():
            selected=select(score['oof'],cp['oof'],y[tr],costs[tr],strategy,mask)
            selections[name][scope]=selected
            for domain,idx in indices.items():
                pick=choices(score[domain],cp[domain],strategy,selected['parameter'],selected['constant'])
                if scope=='live':picks[domain][name]=pick
                sensitivity.append({'method':name,'selection_scope':scope,'evaluation':domain,**metrics(pick,y[idx],costs[idx])})
        models[name]={'fitted':fitted,'strategy':strategy,'selection':selections[name]['live'],'config':config}
        for domain in indices:
            saved_arrays[name+'__'+domain+'__score']=score[domain]
            saved_arrays[name+'__'+domain+'__cost']=cp[domain]

    for family,cols in FAMILIES.items():
        print('Fitting feature family:',family,flush=True)
        xx=x[tr][:,cols];targets={'validation':x[va][:,cols],'test':x[te][:,cols]}
        cp,cm=cost_predictions(xx,costs[tr],all_groups[tr],targets)
        for kind in ['lr','hgb']:
            raw,cal,fitted=nested_pair_predictions(xx,y[tr],all_groups[tr],targets,kind,live if calibration_scope=='live' else None)
            for mode,score in [('raw',raw),('cal',cal)]:
                name=family+'_'+kind+'_'+mode
                for domain,idx in indices.items():
                    for scope,mask in ([('all',np.ones(len(idx),bool)),('live',live)] if domain=='oof' else [('all',np.ones(len(idx),bool))]):
                        for role in [0,1]:
                            actual=y[idx][mask,role];p=score[domain][mask,role]
                            diagnostics.append({'method':name,'evaluation':domain,'scope':scope,'role':['small','large'][role],
                                'n':len(p),'predicted_mean':float(p.mean()),'observed_mean':float(actual.mean()),
                                'brier':float(brier_score_loss(actual,p)),
                                'auc':float(roc_auc_score(actual,p)) if len(np.unique(actual))>1 else None})
                for strategy in ['a','b']:
                    save_method(name+'_'+strategy,score,cp,strategy,{'kind':kind,'mode':mode,'cols':cols,'pair':fitted,'cost':cm,'calibration_scope':calibration_scope})
        for kind in ['gain_ridge','gain_hgb','joint_hgb']:
            score,gm=gain_predictions(xx,y[tr],all_groups[tr],targets,kind)
            save_method(family+'_'+kind+'_b',score,cp,'b',{'kind':kind,'cols':cols,'gain':gm,'cost':cm})
        for scope,mask in [('old',~live),('live',live)]:
            learning_diagnostics.append({'scope':scope,'n':int(mask.sum()),'small_accuracy':float(y[tr][mask,0].mean()),'large_accuracy':float(y[tr][mask,1].mean())}) if family=='query' else None

    # Existing policies are frozen external comparators, never candidates for new selection.
    old=__import__('tool_router.common',fromlist=['read_jsonl']).read_jsonl('artifacts/results/tol_0.01/test_decisions.jsonl')
    lookup={(r['id'],r['method']):r for r in old}
    for method in ['query_a','query_b','tool_a','tool_b','extended_a','extended_b']:
        picks['test']['original_'+method]=np.array([lookup[tasks[i]['id'],method]['selected_role']=='large' for i in te])
    methods=list(selections)
    comparisons=[]
    for kind in ['lr_raw','lr_cal','hgb_raw','hgb_cal']:
        for f in ['tool','extended']:
            for s in ['a','b']:comparisons.append((f+'_'+kind+'_'+s,'query_'+kind+'_'+s))
        for f in FAMILIES:comparisons.append((f+'_'+kind+'_b',f+'_'+kind+'_a'))
    for f in FAMILIES:
        for kind in ['gain_ridge','gain_hgb','joint_hgb']:
            comparisons.append((f+'_'+kind+'_b',f+'_lr_raw_b'))
    comparisons += [('tool_lr_cal_b','tool_lr_raw_b'),('tool_hgb_raw_b','tool_lr_raw_b'),
                    ('original_tool_b','original_query_b'),('original_tool_b','original_tool_a')]
    weights=bootstrap_weights(all_groups[te],repetitions)
    family_alpha=.05/(2*len(comparisons))
    paired=[]
    for a,b in comparisons:
        result={'candidate':a,'baseline':b,**paired_stats(picks['test'][a],picks['test'][b],y[te],costs[te],weights,family_alpha)}
        result['noninferior_margin_1pp_one_sided95']=result['accuracy_lower_one_sided95']>-.01
        result['cost_lower_one_sided95']=result['cost_upper_one_sided95_usd']<0
        result['both_familywise_bounds_pass']=result['accuracy_lower_familywise']>-.01 and result['cost_upper_familywise_usd']<0
        paired.append(result)
    summaries=[];decisions_out=[];random_matched=[]
    for domain,idx in indices.items():
        for name,pick in picks[domain].items():
            scopes=[('all',np.ones(len(idx),bool)),('live',live)] if domain=='oof' else [('all',np.ones(len(idx),bool))]
            for scope,mask in scopes:
                metric=metrics(pick[mask],y[idx][mask],costs[idx][mask])
                summaries.append({'evaluation':domain,'scope':scope,'method':name,'n':int(mask.sum()),**metric,
                   'saving_vs_large':1-metric['avg_cost_usd']/costs[idx][mask,1].mean()})
            if domain=='test':
                fraction=pick.mean()
                rm={'method':name,'large_calls':int(pick.sum()),'accuracy':metrics(pick,y[idx],costs[idx])['accuracy'],
                    'random_expected_accuracy':float(((1-fraction)*y[idx,0]+fraction*y[idx,1]).mean()),
                    'avg_cost_usd':metrics(pick,y[idx],costs[idx])['avg_cost_usd'],
                    'random_expected_avg_cost_usd':float(((1-fraction)*costs[idx,0]+fraction*costs[idx,1]).mean())}
                random_matched.append(rm)
                decisions_out.extend({'id':tasks[i]['id'],'method':name,'large':bool(v),'success':int(y[i,int(v)]),'cost_usd':float(costs[i,int(v)])} for i,v in zip(idx,pick))
    joblib.dump(models,out/'routers.joblib')
    np.savez_compressed(out/'predictions.npz',**saved_arrays)
    csv_file(out/'summary.csv',summaries);csv_file(out/'calibration.csv',diagnostics);csv_file(out/'selection_sensitivity.csv',sensitivity)
    write_json(out/'paired_comparisons.json',paired);write_json(out/'selections.json',selections)
    write_json(out/'random_matched.json',random_matched);write_jsonl(out/'test_decisions.jsonl',decisions_out)
    write_json(out/'domain_diagnostics.json',learning_diagnostics)
    # Calibration reliability tables, based only on outer OOF Live predictions.
    reliability=[]
    for name in methods:
        if not name.endswith('_a'):continue
        p=saved_arrays[name+'__oof__score'][live,0];actual=y[tr][live,0]
        for lower in np.arange(0,1,.1):
            mask=(p>=lower)&(p<lower+.1 if lower<.9 else p<=1)
            if mask.any():reliability.append({'method':name,'lower':float(lower),'n':int(mask.sum()),'predicted':float(p[mask].mean()),'actual':float(actual[mask].mean())})
    csv_file(out/'reliability_oof_live.csv',reliability)
    make_report(out,summaries,diagnostics,paired,selections,random_matched)
    report_path=out/'report.md'
    report_path.write_text('Calibration training scope: '+calibration_scope+' (live: original Live training tasks only; mixed: all original training tasks).\n\n'+report_path.read_text(),encoding='utf-8')
    import shutil
    shutil.copy2(__file__,out/'code_snapshot.py')
    plot(out,summaries)
    result={'status':'complete','out':str(out),'new_routers':len(methods),'new_paid_calls':0,
            'selection':'training group OOF Live only; original validation and test are descriptive',
            'exploratory':True,'bootstrap_comparisons':len(paired),'both_familywise_bounds_pass':sum(p['both_familywise_bounds_pass'] for p in paired)}
    write_json(out/'completion.json',result)
    return result


def make_report(out,summaries,diagnostics,paired,selections,random_matched):
    lines=['# Offline Router Extension: Exploratory Study','',
      'The original test set was already inspected. This extension is exploratory, not a new confirmatory evaluation. No Modal or other model API was called.',
      'New thresholds use five-fold tool-group OOF predictions for the 982 Live training tasks. Base models use all 1,982 training tasks. External validation/test data do not select parameters.',
      'Calibration uses four-fold group OOF predictions within each outer training fold. Final calibrators use training OOF scores from the stated calibration scope. HGB uses fixed shallow-tree settings with no random early stopping.',
      'Each feature family compares LR/HGB, raw/calibrated probabilities, and A/B rules, plus direct signed-gain Ridge/HGB and four-state joint HGB: 33 routers.',
      'Always Small/Large are explicit threshold candidates, ensuring a feasible endpoint. This changes the original protocol; differences from old results cannot be attributed entirely to the model family.','',
      '## Test results','', '|Method|Accuracy|Active estimated USD / 1,000 tasks|Saving|Large-model fraction|','|---|---:|---:|---:|---:|']
    for r in summaries:
        if r['evaluation']=='test':
            lines.append(f"|{r['method']}|{r['accuracy']:.2%}|{1000*r['avg_cost_usd']:.4f}|{r['saving_vs_large']:.2%}|{r['large_fraction']:.1%}|")
    lines+=['','## Paired statistics','',
       'Paired bootstrap over test tool groups uses 10,000 draws, or the number specified in the command, holding fitted models fixed. Accuracy differences are percentage points; cost differences are USD per 1,000 tasks.',
       'Noninferiority uses a one-percentage-point margin and a one-sided 95% lower bound. Lower cost uses a one-sided 95% upper bound. Conservative Bonferroni simultaneous bounds use alpha=0.05/(2*number of comparisons) per tail. These are exploratory checks, not preregistered confirmatory conclusions.',
       '|Candidate vs baseline|Accuracy difference and two-sided 95% CI|Cost difference and two-sided 95% CI|One-sided noninferiority|One-sided lower cost|Simultaneous bounds pass|',
       '|---|---|---|---|---|---|']
    for r in paired:
        ai=[100*v for v in r['accuracy_ci95']];ci=[1000*v for v in r['cost_ci95_usd']]
        lines.append(f"|{r['candidate']} vs {r['baseline']}|{100*r['accuracy_difference']:+.2f} [{ai[0]:+.2f}, {ai[1]:+.2f}]|{1000*r['cost_difference_usd']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]|{r['noninferior_margin_1pp_one_sided95']}|{r['cost_lower_one_sided95']}|{r['both_familywise_bounds_pass']}|")
    lines+=['','## Interpretation and limitations','',
       'OOF results in summary.csv were used to select thresholds. Selected-policy OOF performance is optimistically selected and is not independent validation.',
       'External validation contains 130 tasks/28 groups; test contains 197 tasks/53 groups. Multiple comparisons increase chance findings. Do not present the test leaderboard winner as a preregistered winner.',
       'selection_sensitivity.csv also selects thresholds using all 1,982 OOF training tasks. Primary selection using Live OOF addresses a known domain difference and was designed after inspecting the original experiment.',
       'calibration.csv includes Brier scores, AUC, predicted means, and observed means. Lower Brier is better; AUC measures ranking. Better calibration need not improve ranking or routing.',
       'random_matched.json gives the expectation for random selection with the same number of upgrades, not the same dollar budget. Cost excludes startup, idle time, failures, storage, and router compute, and does not capture timing variation across repeated inference runs.',
       'routers.joblib and predictions.npz contain fitted models and scores. Load joblib files only from trusted sources. Confirmatory validation requires new, previously uninspected tool groups.','']
    (out/'report.md').write_text('\n'.join(lines),encoding='utf-8')


def plot(out,records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,6))
    for family,color in [('query','tab:blue'),('tool','tab:orange'),('extended','tab:green')]:
        rs=[r for r in records if r['evaluation']=='test' and r['method'].startswith(family+'_')]
        ax.scatter([r['avg_cost_usd']*1000 for r in rs],[r['accuracy']*100 for r in rs],label=family,color=color,alpha=.7)
    for name in ['always_small','always_large','tool_lr_raw_b','tool_hgb_cal_b','tool_gain_hgb_b','original_tool_b']:
        r=next(r for r in records if r['evaluation']=='test' and r['method']==name)
        ax.scatter(r['avg_cost_usd']*1000,r['accuracy']*100,marker='x',color='black')
        ax.annotate(name,(r['avg_cost_usd']*1000,r['accuracy']*100),fontsize=7,xytext=(3,4),textcoords='offset points')
    ax.set(xlabel='Estimated active USD / 1000 tasks',ylabel='Test accuracy (%)',title='Exploratory routers: previously inspected test set')
    ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(out/'tradeoff.png',dpi=180);plt.close(fig)
