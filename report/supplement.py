"""Additional report analyses. Uses saved responses only; never invokes a model."""
from pathlib import Path
import sys,json,csv,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from tool_router.common import read_jsonl,write_json
from tool_router.experiment import split_indices
from tool_router.exploration import bootstrap_weights
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'report';FIG=OUT/'figures';FIG.mkdir(exist_ok=True)

def main():
 tasks=read_jsonl(ROOT/'data/tasks.jsonl');tr,va,te,g=split_indices(tasks,42)
 labels={r['id']:r for r in read_jsonl(ROOT/'artifacts/results/tol_0.01/labels.jsonl')}
 y=np.array([[labels[tasks[i]['id']][r+'_success'] for r in ['small','large']] for i in te],float)
 cost=np.array([[labels[tasks[i]['id']][r+'_cost'] for r in ['small','large']] for i in te])
 orig=read_jsonl(ROOT/'artifacts/results/tol_0.01/test_decisions.jsonl')
 pick={(r['id'],r['method']):r['selected_role']=='large' for r in orig}
 ext=read_jsonl(ROOT/'artifacts/exploration/test_decisions.jsonl')
 for r in ext:pick[r['id'],'new_'+r['method']]=r['large']
 weights=bootstrap_weights(g[te],10000,42);den=weights.sum(axis=1)
 methods=['query_b','tool_a','tool_b','extended_a','extended_b','new_tool_hgb_cal_a','new_tool_hgb_cal_b','new_tool_joint_hgb_b']
 results=[]
 for method in methods:
  chosen=np.array([pick[tasks[i]['id'],method] for i in te],int);idx=np.arange(len(te))
  rc=cost[idx,chosen];ry=y[idx,chosen]
  cm=cost.mean(axis=0);ym=y.mean(axis=0)
  fraction=float(np.clip((rc.mean()-cm[0])/(cm[1]-cm[0]),0,1))
  reference=(1-fraction)*ym[0]+fraction*ym[1]
  bc=np.column_stack([weights@cost[:,r]/den for r in [0,1]])
  by=np.column_stack([weights@y[:,r]/den for r in [0,1]])
  bf=np.clip((weights@rc/den-bc[:,0])/(bc[:,1]-bc[:,0]),0,1)
  delta=weights@ry/den-((1-bf)*by[:,0]+bf*by[:,1])
  row={'method':method,'router_accuracy':float(ry.mean()),'router_avg_cost_usd':float(rc.mean()),
       'equal_expected_cost_random_large_probability':fraction,'random_expected_accuracy':float(reference),
       'accuracy_advantage':float(ry.mean()-reference),'advantage_ci95':np.quantile(delta,[.025,.975]).tolist(),
       'note':'Exploratory comparison with uniformly random upgrades at equal EXPECTED mean cost; not an exact finite-sample dollar budget. Costs/fractions recomputed in each tool-group bootstrap.'}
  row['large_only_recovered']=int(((y[:,0]==0)&(y[:,1]==1)&(chosen==1)).sum())
  row['large_only_missed']=int(((y[:,0]==0)&(y[:,1]==1)&(chosen==0)).sum())
  row['small_only_lost']=int(((y[:,0]==1)&(y[:,1]==0)&(chosen==1)).sum())
  row['small_only_preserved']=int(((y[:,0]==1)&(y[:,1]==0)&(chosen==0)).sum())
  row['observed_large_fraction']=float(chosen.mean());results.append(row)
 write_json(OUT/'supplementary_results.json',{'status':'Exploratory analyses for report; test set was previously inspected','draws':10000,'seed':42,
      'observations_sha256':hashlib.sha256((ROOT/'artifacts/run/observations.jsonl').read_bytes()).hexdigest(),'equal_expected_cost_random':results})
 # Primary cost-quality evidence; chosen policies, never test-tuned thresholds.
 rs=json.loads((ROOT/'artifacts/results/tol_0.01/metrics.json').read_text())
 fig,ax=plt.subplots(figsize=(6.3,3.1));names=['always_small','always_large','query_b','tool_a','tool_b','extended_a','extended_b','oracle_upper_bound']
 styles={'always_small':('0.35','s'),'always_large':('0.35','s'),'query_b':('tab:blue','o'),'tool_a':('tab:orange','^'),'tool_b':('tab:orange','o'),'extended_a':('tab:green','^'),'extended_b':('tab:green','o'),'oracle_upper_bound':('black','*')}
 for r in rs:
  if r['method'] not in names:continue
  color,marker=styles[r['method']];x=1000*r['avg_cost_usd'];a=100*r['accuracy']
  ax.scatter(x,a,color=color,marker=marker,s=45,label=r['method'].replace('_',' '))
 ax.set(xlabel='Estimated active USD per 1,000 tasks',ylabel='Test accuracy (%)',xlim=(.35,2.4),ylim=(56,84))
 ax.grid(alpha=.2);ax.legend(loc='lower right',fontsize=8.5,ncol=2);fig.tight_layout();fig.savefig(FIG/'primary_tradeoff.pdf');plt.close(fig)
 # Domain shift and fold concentration.
 fig,axes=plt.subplots(1,2,figsize=(6.3,2.6))
 cats=['Old train','Live train','Validation','Test'];split_ids=[[i for i in tr if not tasks[i]['id'].startswith('live_')],[i for i in tr if tasks[i]['id'].startswith('live_')],va,te]
 for role,color,offset in [('small','tab:blue',-.16),('large','tab:orange',.16)]:
  means=[100*np.mean([labels[tasks[i]['id']][role+'_success'] for i in ix]) for ix in split_ids]
  axes[0].bar(np.arange(4)+offset,means,width=.32,label=role,color=color)
 axes[0].set_xticks(np.arange(4),cats,rotation=20,ha='right',fontsize=8);axes[0].set_ylim(0,100);axes[0].set_ylabel('Accuracy (%)');axes[0].legend(fontsize=8)
 folds=json.loads((ROOT/'artifacts/exploration_comparison/fold_domain_diagnostics.json').read_text());old=np.array([r['held_old_n'] for r in folds]);live=np.array([r['held_live_n'] for r in folds])
 axes[1].bar(np.arange(5),old,label='Old',color='0.65');axes[1].bar(np.arange(5),live,bottom=old,label='Live',color='tab:blue')
 axes[1].set_xticks(np.arange(5),['1','2','3','4','5']);axes[1].set_xlabel('Held-out group fold');axes[1].set_ylabel('Tasks');axes[1].legend(fontsize=8)
 fig.tight_layout();fig.savefig(FIG/'domain_and_folds.pdf');plt.close(fig)
 # Supplemental equal-expected-cost comparison.
 fig,ax=plt.subplots(figsize=(3.2,2.45))
 for i,r in enumerate(results):
  val=100*r['accuracy_advantage'];lo,hi=[100*x for x in r['advantage_ci95']]
  ax.errorbar(val,i,xerr=[[val-lo],[hi-val]],fmt='o',color='tab:blue',capsize=2)
 ax.axvline(0,color='0.3',linestyle='--');ax.set_yticks(range(len(results)),['Query B','Tool A','Tool B','Extended A','Extended B','Cal. HGB A','Cal. HGB B','Joint HGB B'],fontsize=8);ax.invert_yaxis();ax.set_xlabel('Accuracy advantage vs random (pp)',fontsize=8);ax.tick_params(axis='x',labelsize=8);ax.grid(axis='x',alpha=.2)
 fig.tight_layout();fig.savefig(FIG/'equal_budget_random.pdf');plt.close(fig)
 print(json.dumps(results,indent=2))

if __name__=='__main__':main()
