import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import Mock,patch
import numpy as np
from openai.types.chat import ChatCompletion
from tool_router.common import load_config,read_jsonl,write_json,write_jsonl
from tool_router.collect import collect,official_checker
from tool_router.data import COMMIT
from tool_router.provider import call_model,compute_rate,model_settings,reserve_cost
from tool_router.experiment import split_indices,decisions,run_experiment


def task(i=0):
    return {'id':str(i),'category':'simple','messages':[{'role':'user','content':f'Compute {i}'}],
            'tools':[{'name':f'math.f_{i}','parameters':{'type':'dict','properties':{'x':{'type':'integer'}},'required':['x']}}],
            'ground_truth':[], 'synthetic':False}


class Tests(unittest.TestCase):
    def test_bundled_checker_no_group_leakage(self):
        official_checker(json.loads(Path('data/manifest.json').read_text()))
        tasks=read_jsonl('data/tasks.jsonl');tr,va,te,g=split_indices(tasks,42)
        self.assertEqual([len(tr),len(va),len(te)],[1982,130,197])
        for a,b in [(tr,va),(tr,te),(va,te)]:self.assertFalse(set(g[a])&set(g[b]))
        ids=set(json.loads(Path('data/pilot_ids.json').read_text()))
        self.assertEqual(len(ids),200)
        self.assertTrue(ids <= {t['id'] for t in tasks if t['split']=='train'})

    def test_server_compute_cost_and_tool_name_restoration(self):
        cfg=load_config('config.json');price=model_settings(cfg,'small')
        raw={'id':'mock','object':'chat.completion','created':0,'model':price['model'],
             'usage':{'prompt_tokens':100,'completion_tokens':10,'total_tokens':110},
             'choices':[{'index':0,'finish_reason':'tool_calls','message':{'role':'assistant','content':None,
                'tool_calls':[{'id':'t','type':'function','function':{'name':'math_f_0','arguments':'{"x":3}'}}]}}],
             'modal_measurement':{'active_seconds':2.5,'revision':cfg['small']['revision']}}
        client=Mock();client.chat.completions.create.return_value=ChatCompletion.model_validate(raw)
        result=call_model(client,task(),price,2048)
        self.assertEqual(result['calls'],[{'math.f_0':{'x':3}}])
        self.assertAlmostEqual(result['cost_usd'],2.5*compute_rate(cfg['billing']))
        self.assertEqual(result['billing_basis'],'active_compute_estimate')
        self.assertAlmostEqual(reserve_cost(task(),price,2048),180*compute_rate(cfg['billing']))

    def test_pilot_resume_and_full_no_repeat(self):
        cfg=load_config('config.json')
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);write_jsonl(base/'tasks.jsonl',[task(0),task(1)]);write_json(base/'manifest.json',{'commit':COMMIT})
            response={'cost_usd':.001,'calls':[],'parse_error':None,'finish_reason':'stop','raw':{}}
            with patch('tool_router.collect.official_checker'),patch('tool_router.collect.make_client'),patch('tool_router.collect.call_model',side_effect=lambda *a:copy.deepcopy(response)) as call:
                collect(base/'tasks.jsonl',cfg,base/'run',1.,task_ids={'0'});self.assertEqual(call.call_count,2)
                collect(base/'tasks.jsonl',cfg,base/'run',1.,task_ids={'0'});self.assertEqual(call.call_count,2)
                collect(base/'tasks.jsonl',cfg,base/'run',1.);self.assertEqual(call.call_count,4)
                self.assertEqual(len(read_jsonl(base/'run/observations.jsonl')),4)

    def test_provider_error_stops_without_retry(self):
        cfg=load_config('config.json')
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);write_jsonl(base/'tasks.jsonl',[task()]);write_json(base/'manifest.json',{'commit':COMMIT})
            with patch('tool_router.collect.official_checker'),patch('tool_router.collect.make_client'),patch('tool_router.collect.call_model',side_effect=TimeoutError('uncertain charge')) as call:
                result=collect(base/'tasks.jsonl',cfg,base/'run',1.)
                self.assertEqual(result['errors'],1);self.assertEqual(call.call_count,1)
                self.assertIn('uncertain charge',(base/'run/errors.jsonl').read_text())

    def test_signed_cost_incremental_decision(self):
        np.testing.assert_array_equal(decisions(np.array([[.7,.9],[.9,.8],[.6,.6]]),np.array([[.001,.01],[.01,.001],[.001,.001]]),'b',20.),[True,True,False])

    def test_complete_offline_router_pipeline(self):
        cfg=load_config('config.json');rows=[]
        for i in range(90):
            t=task(i);t['synthetic']=True;t['split']='train' if i<54 else ('validation' if i<72 else 'test')
            rows.append({'task':t,'small':{'success':int(i%3!=0),'cost_usd':.001+(i%4)*.0001},'large':{'success':int(i%11!=0),'cost_usd':.005+(i%4)*.0002}})
        with tempfile.TemporaryDirectory() as d:
            result=run_experiment(rows,cfg,d);self.assertEqual(result['n'],90)
            self.assertTrue((Path(d)/'routers.joblib').exists())
            metrics=json.loads((Path(d)/'metrics.json').read_text())
            self.assertIn('extended_b',{r['method'] for r in metrics})
            self.assertTrue((Path(d)/'random_matched.json').exists())

if __name__=='__main__':unittest.main()
