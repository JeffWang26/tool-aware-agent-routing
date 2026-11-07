import unittest
from unittest.mock import Mock
import numpy as np
from tool_router.exploration import (folds, signed_gain, joint_gain, select,
    nested_pair_predictions, bootstrap_weights, paired_stats)


class ExplorationTests(unittest.TestCase):
    def test_group_folds_never_share_tools(self):
        g=np.repeat(np.arange(20),3)
        held=[]
        for tr,va in folds(g):
            self.assertFalse(set(g[tr])&set(g[va]));held.extend(va)
        self.assertEqual(sorted(held),list(range(len(g))))

    def test_signed_gain_keeps_harmful_upgrades(self):
        y=np.array([[0,0],[0,1],[1,0],[1,1]])
        np.testing.assert_array_equal(signed_gain(y),[0,1,-1,0])

    def test_joint_probabilities_use_help_minus_harm(self):
        m=Mock();m.classes_=np.array([1,2,3]);m.predict_proba.return_value=np.array([[.2,.3,.5]])
        np.testing.assert_allclose(joint_gain(m,np.zeros((1,2))),[-.1])

    def test_b_has_explicit_feasible_large_endpoint(self):
        y=np.column_stack([np.zeros(20,dtype=int),np.ones(20,dtype=int)])
        p=np.column_stack([np.full(20,.9),np.full(20,.1)])
        c=np.tile([.001,.01],(20,1))
        result=select(p,c,y,c,'b',np.ones(20,bool))
        self.assertIs(result['constant'],True)
        self.assertEqual(result['accuracy'],1.)

    def test_threshold_ignores_labels_outside_selection_mask(self):
        y=np.array([[0,1],[1,1],[0,0],[1,0]]);c=np.tile([.001,.01],(4,1));p=np.array([[.2,.8],[.8,.9],[.3,.8],[.5,.9]])
        mask=np.array([True,True,False,False]);r1=select(p,c,y,c,'a',mask)
        y[~mask]=1-y[~mask];r2=select(p,c,y,c,'a',mask)
        self.assertEqual(r1,r2)

    def test_nested_calibration_excludes_outer_held_labels(self):
        rng=np.random.default_rng(42);x=rng.uniform(0,5,(60,2));y=rng.integers(0,2,(60,2));g=np.repeat(np.arange(20),3)
        _,held=folds(g)[0]
        raw1,cal1,_=nested_pair_predictions(x,y,g,{},'lr')
        altered=y.copy();altered[held]=1-altered[held]
        raw2,cal2,_=nested_pair_predictions(x,altered,g,{},'lr')
        np.testing.assert_allclose(raw1['oof'][held],raw2['oof'][held])
        np.testing.assert_allclose(cal1['oof'][held],cal2['oof'][held])

    def test_identical_policy_is_noninferior_but_not_cheaper(self):
        y=np.array([[1,1],[0,1],[1,0],[0,0]])
        costs=np.tile([.001,.01],(4,1));pick=np.ones(4,dtype=bool)
        result=paired_stats(pick,pick,y,costs,bootstrap_weights(np.arange(4),1000))
        self.assertEqual(result['accuracy_ci95'],[0.,0.])
        self.assertEqual(result['cost_ci95_usd'],[0.,0.])

if __name__=='__main__':unittest.main()
