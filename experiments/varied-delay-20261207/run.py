"""Mixed network-condition XGBoost update with whole-capture train/validation/test."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss
from xgboost import XGBClassifier

from bip324_traffic_ml.artifacts import new_directory, write_json, file_identity
from bip324_traffic_ml.evaluation import evaluate, evaluate_transport_windows
from bip324_traffic_ml.features import FEATURE_COLUMNS, FEATURE_SCHEMA, feature_frame
from bip324_traffic_ml.training.data import ACTIVITY_CLASSES, load_datasets

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUTPUT = ROOT/'artifacts/experiments/varied-delay-20261207'


def validate_split(fitting, validation, test):
    sets = list(map(set, (fitting, validation, test)))
    if any(sets[a] & sets[b] for a,b in ((0,1),(0,2),(1,2))):
        raise ValueError('Captures cannot cross fitting/validation/test partitions')


def paths_for(paths, runs):
    result = [p for p in paths if p.parent.name in runs]
    if {p.parent.name for p in result} != set(runs):
        raise ValueError(f'Missing prepared runs: {sorted(set(runs)-{p.parent.name for p in result})}')
    return result


def score(frame, model, classes, output, context):
    output.mkdir()
    guesses = np.asarray(classes)[model.predict_proba(feature_frame(frame)).argmax(axis=1)]
    detection = output/'transport'; detection.mkdir()
    transport = evaluate_transport_windows(frame, guesses, detection, context)
    valid = frame.label_activity.isin(ACTIVITY_CLASSES).to_numpy()
    activity = output/'activity'; activity.mkdir()
    metrics = evaluate(frame.loc[valid], guesses[valid], activity, classes, context)
    return {'transport': transport, 'activity': metrics}


def main():
    plan = json.loads((HERE/'plan.json').read_text())
    original = ROOT/'models/steady-update-20261124-mixed_full-xgboost'
    manifest = json.loads((original/'training_manifest.json').read_text())
    old_paths = [ROOT/p for p in json.loads((ROOT/'experiments/steady-update-20261124/dataset_inputs.json').read_text())]
    new_paths = sorted((ROOT/'data-varied-delay-v1').glob('*/event_samples.csv'))
    paths = old_paths + new_paths
    fitting = sorted((set(manifest['training_runs']) - set(plan['old_validation_runs'])) | set(plan['new_training_runs']))
    validations = {'previous': plan['old_validation_runs'], 'varied-delay': plan['new_validation_runs']}
    tests = {'previous': manifest['test_runs'], 'varied-delay': plan['new_test_runs']}
    validate_split(fitting, sum(validations.values(),[]), sum(tests.values(),[]))
    # Require complete campaign before producing a model or evaluating any new test.
    paths_for(paths, fitting + sum(validations.values(),[]) + sum(tests.values(),[]))
    sources = [file_identity(p) for p in paths]
    frozen = file_identity(original/'model.json',checksum=True)
    with new_directory(OUTPUT) as target:
        write_json(target/'protocol.json', {**plan, 'fitting_runs': fitting, 'test_runs': tests,
                                           'sources': sources, 'original_weights': frozen})
        print('[load] fitting all eligible windows',flush=True)
        frame = load_datasets(paths_for(paths, fitting))
        if frame.attrs.get('evaluation_only_runs'):
            raise ValueError('Evaluation-only captures cannot enter fitting')
        frame = frame.loc[frame.label_activity.isin(ACTIVITY_CLASSES)].reset_index(drop=True)
        classes = sorted(frame.label_activity.unique())
        if set(classes) != set(ACTIVITY_CLASSES):
            raise ValueError('Missing training activity classes')
        features = feature_frame(frame)
        labels = pd.Categorical(frame.label_activity,categories=classes).codes
        counts = np.bincount(labels,minlength=len(classes))
        weights = np.minimum(len(labels)/(len(classes)*counts[labels]),20)
        training_counts = frame.label_activity.value_counts().to_dict()
        del frame
        validation_frames = {name: load_datasets(paths_for(paths,runs)) for name,runs in validations.items()}
        models = {}; results = {}
        for name, config in plan['candidates'].items():
            print('[fit]',name,len(labels),'windows',flush=True)
            model = XGBClassifier(**config,**plan['common_configuration'],random_state=plan['seed'],
                                  objective='multi:softprob',num_class=len(classes),eval_metric='mlogloss')
            model.fit(features,labels,sample_weight=weights)
            directory = target/name; directory.mkdir()
            model.save_model(directory/'model.json')
            write_json(directory/'class_labels.json',classes)
            write_json(directory/'feature_columns.json',list(FEATURE_COLUMNS))
            write_json(directory/'training_manifest.json',{
                'model':'XGBoost','training_runs':fitting,'validation_runs':validations,'test_runs':sum(tests.values(),[]),
                'training_samples':len(labels),'training_class_counts':training_counts,'feature_schema':FEATURE_SCHEMA,
                'configuration':{**config,**plan['common_configuration'],'seed':plan['seed']},
                'window_seconds':.25,'analysis_mode':'retrospective','datasets':sources,
                'feature_policy':'34 allowlisted passive features; IPs, ports and logs excluded',
            })
            p = model.predict_proba(features)
            training = {'macro_f1':float(f1_score(labels,p.argmax(axis=1),average='macro')),
                        'log_loss':float(log_loss(labels,p,labels=np.arange(len(classes))))}
            del p
            scores = {}
            for domain, rows in validation_frames.items():
                scores[domain] = score(rows,model,classes,directory/f'validation-{domain}',{'candidate':name,'domain':domain})
            selection_score = float(np.mean([s['activity']['macro_f1'] for s in scores.values()]))
            results[name] = {'training':training,'validation':scores,'selection_score':selection_score}
            models[name] = model
            print('[validation]',name,'mean macro F1',selection_score,flush=True)
        selected = max(results,key=lambda name:results[name]['selection_score'])
        write_json(target/'selection.json',{'selected':selected,'candidates':results})
        del features, validation_frames
        baseline = XGBClassifier(); baseline.load_model(original/'model.json'); baseline.set_params(n_jobs=4,device='cpu')
        baseline_classes = json.loads((original/'class_labels.json').read_text())
        external = {}
        for domain, runs in tests.items():
            rows = load_datasets(paths_for(paths,runs))
            external[domain] = {}
            for name, model, names in [('original',baseline,baseline_classes),(selected,models[selected],classes)]:
                print('[test]',domain,name,len(rows),'windows',flush=True)
                external[domain][name] = score(rows,model,names,target/f'test-{domain}-{name}',{'model':name,'domain':domain,'selection_locked':True})
        write_json(target/'summary.json',{'selected':selected,'candidates':results,'test':external,'training_samples':len(labels)})
        for identity in sources:
            if identity != file_identity(Path(identity['path'])):
                raise ValueError('Source changed during experiment')
        assert frozen == file_identity(original/'model.json',checksum=True)
    print('[done]',OUTPUT,flush=True)


if __name__ == '__main__': main()
