"""Small XGBoost regularization pilot; shared-delay data never enters fitting."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss
from xgboost import XGBClassifier

from bip324_traffic_ml.artifacts import new_directory, write_json, file_identity
from bip324_traffic_ml.features import feature_frame, FEATURE_COLUMNS
from bip324_traffic_ml.training.data import load_datasets, ACTIVITY_CLASSES
from bip324_traffic_ml.evaluation import evaluate, evaluate_transport_windows

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUTPUT = ROOT / 'artifacts/experiments/regularization-20261126'
SEED = 20261126
VALIDATION = ['ml-mainnet-v2-007', 'ml-steady-v1-017', 'ml-v2-coverage-012', 'ml-vm-v2-007']
CANDIDATES = {
    'sampled-reference': dict(n_estimators=400, max_depth=5, min_child_weight=2, reg_lambda=1., reg_alpha=0., gamma=0.),
    'fewer-trees': dict(n_estimators=150, max_depth=5, min_child_weight=2, reg_lambda=1., reg_alpha=0., gamma=0.),
    'regularized': dict(n_estimators=150, max_depth=3, min_child_weight=10, reg_lambda=10., reg_alpha=.5, gamma=.2),
}


def sample_targets(frame, rng, limit=5000):
    """Keep capture diversity, uniform targets plus up to 20 rare-class targets."""
    valid = frame[frame.label_activity.isin(ACTIVITY_CLASSES)]
    chosen = set(rng.choice(valid.index.to_numpy(), min(limit, len(valid)), replace=False))
    for _, group in valid.groupby('label_activity'):
        chosen.update(rng.choice(group.index.to_numpy(), min(20, len(group)), replace=False))
    return valid.loc[sorted(chosen)].copy()


def score(frame, guesses, directory, classes, context):
    directory.mkdir()
    detection = directory / 'transport'; detection.mkdir()
    transport = evaluate_transport_windows(frame, guesses, detection, context)
    valid = frame.label_activity.isin(ACTIVITY_CLASSES).to_numpy()
    activity = directory / 'activity'; activity.mkdir()
    metrics = evaluate(frame.loc[valid], guesses[valid], activity, classes, context)
    return {'transport': transport, 'activity': metrics}


def main():
    manifest = json.loads((ROOT/'models/steady-update-20261124-mixed_full-xgboost/training_manifest.json').read_text())
    inputs = [ROOT/p for p in json.loads((ROOT/'experiments/steady-update-20261124/dataset_inputs.json').read_text())]
    training_runs = set(manifest['training_runs']) - set(VALIDATION)
    assert set(VALIDATION) <= set(manifest['training_runs'])
    assert not training_runs & set(manifest['test_runs'])
    rng = np.random.default_rng(SEED)
    samples = []; identities = []; population = {}; sampled = {}
    for path in inputs:
        if path.parent.name not in training_runs:
            continue
        frame = load_datasets([path])
        if frame.attrs.get('evaluation_only_runs'):
            raise ValueError('Evaluation-only input cannot enter fitting')
        population[path.parent.name] = frame.label_activity.value_counts().to_dict()
        subset = sample_targets(frame, rng)
        sampled[path.parent.name] = subset.label_activity.value_counts().to_dict()
        samples.append(subset); identities.append(file_identity(path))
    train = pd.concat(samples, ignore_index=True)
    classes = sorted(train.label_activity.unique())
    assert set(classes) == set(ACTIVITY_CLASSES)
    validation = load_datasets([p for p in inputs if p.parent.name in VALIDATION])
    mask = validation.label_activity.isin(classes).to_numpy()
    x = feature_frame(train); xv = feature_frame(validation)
    y = pd.Categorical(train.label_activity, categories=classes).codes
    yv = pd.Categorical(validation.loc[mask, 'label_activity'], categories=classes).codes
    counts = np.bincount(y, minlength=len(classes))
    weights = np.minimum(len(y)/(len(classes)*counts[y]),20)
    results = {}; models = {}
    with new_directory(OUTPUT) as target:
        write_json(target/'protocol.json', {
            'seed': SEED, 'training_runs': sorted(training_runs), 'validation_runs': VALIDATION,
            'historical_test_runs': manifest['test_runs'], 'candidates': CANDIDATES,
            'sampling': '5000 uniformly sampled unambiguous targets per capture plus up to 20 per class; deduplicate',
            'selection': 'highest internal-validation macro F1 over eight classes; no shared-delay selection',
            'population_counts': population, 'sampled_counts': sampled, 'sources': identities,
            'training_targets': len(train), 'features': list(FEATURE_COLUMNS),
            'scope': 'offline 34-feature XGBoost only; three combined-setting candidates, one seed; pilot, not isolated causal ablation',
            'external_policy': 'shared-delay-001 was inspected before this pilot, so remains diagnostic; future new captures required',
        })
        for name, settings in CANDIDATES.items():
            print(f'[fit] {name}: {len(train)} targets, {len(training_runs)} runs', flush=True)
            model = XGBClassifier(**settings, learning_rate=.05, subsample=.8, colsample_bytree=.8,
                                  objective='multi:softprob', num_class=len(classes), eval_metric='mlogloss',
                                  tree_method='hist', random_state=SEED, n_jobs=4, device='cpu')
            model.fit(x,y,sample_weight=weights)
            models[name] = model
            folder = target/name; folder.mkdir()
            model.save_model(folder/'model.json')
            write_json(folder/'class_labels.json', classes)
            write_json(folder/'feature_columns.json', list(FEATURE_COLUMNS))
            probabilities = model.predict_proba(xv)
            guesses = np.asarray(classes)[probabilities.argmax(axis=1)]
            metrics = score(validation, guesses, folder/'internal-validation',classes, {'candidate':name})
            train_prob = model.predict_proba(x)
            metrics['sampled_training'] = {
                'macro_f1': float(f1_score(y, train_prob.argmax(axis=1), average='macro')),
                'log_loss': float(log_loss(y,train_prob,labels=np.arange(len(classes)))),
            }
            metrics['validation_log_loss'] = float(log_loss(yv,probabilities[mask],labels=np.arange(len(classes))))
            results[name] = metrics
            print('[validation]',name,metrics['activity']['macro_f1'],
                  'noise FP',metrics['transport']['flow_detection']['false_positive'],flush=True)
        selected = max(results,key=lambda name: results[name]['activity']['macro_f1'])
        write_json(target/'selection.json',{'selected':selected,'validation':results})
        model = models[selected]
        external = {}
        for cohort, paths in [
            ('historical', [p for p in inputs if p.parent.name in manifest['test_runs']]),
            ('shared-delay', [ROOT/'data-shared-delay-v1']),
        ]:
            print('[evaluate]',selected,cohort,flush=True)
            frame = load_datasets(paths)
            assert not set(frame.run_id) & (training_runs | set(VALIDATION))
            predicted = np.asarray(classes)[model.predict_proba(feature_frame(frame)).argmax(axis=1)]
            external[cohort] = score(frame,predicted,target/f'selected-{cohort}',classes,{'candidate':selected,'cohort':cohort})
        write_json(target/'summary.json',{'selected':selected, 'validation':results,'external':external})
        for identity in identities:
            assert identity == file_identity(Path(identity['path']))
    print('[done]',OUTPUT,flush=True)


if __name__ == '__main__':
    main()
