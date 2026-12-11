import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from run import validate_split, paths_for, score
from bip324_traffic_ml.features import FEATURE_COLUMNS


class ProtocolTests(unittest.TestCase):
    def test_rejects_capture_leakage(self):
        for fitting, validation, test in [(['a'],['a'],['b']),(['a'],['b'],['a']),(['a'],['b'],['b'])]:
            with self.assertRaises(ValueError): validate_split(fitting,validation,test)

    def test_missing_prepared_capture_is_not_silently_ignored(self):
        with self.assertRaisesRegex(ValueError,'Missing prepared runs'):
            paths_for([Path('data/a/event_samples.csv')], ['a','b'])

    def test_plan_has_load_profiles_in_both_new_holdouts(self):
        plan = json.loads(Path(__file__).with_name('plan.json').read_text())
        validate_split(plan['new_training_runs'],plan['new_validation_runs'],plan['new_test_runs'])
        for key in ['new_validation_runs','new_test_runs']:
            self.assertEqual({(int(run.rsplit('-',1)[1])-1)%3 for run in plan[key]}, {0,1,2})

    def test_ambiguous_activity_remains_in_binary_evaluation_only(self):
        frame = pd.DataFrame({name:[0.,0.,0.] for name in FEATURE_COLUMNS})
        frame['run_id'] = 'r'; frame['flow_id'] = ['a','b','c']; frame['bucket_index'] = 0
        frame['label_activity'] = ['inventory','ambiguous','other']
        frame['label_transport'] = ['bitcoin_v2','bitcoin_v2','other']
        case = self
        class Predictor:
            def predict_proba(self, features):
                case.assertEqual(list(features),list(FEATURE_COLUMNS))
                return np.array([[1.,0.]]*3)
        with tempfile.TemporaryDirectory() as directory:
            metrics = score(frame,Predictor(),['inventory','other'],Path(directory)/'score',{})
        self.assertEqual(metrics['transport']['scored_windows'],3)
        self.assertEqual(metrics['activity']['test_samples'],2)
        self.assertEqual(metrics['transport']['window_detection']['false_positive'],1)


if __name__ == '__main__': unittest.main()
