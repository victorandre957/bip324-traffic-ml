"""Exploratory shared-delay scores after internal-validation selection is locked."""
import json
import numpy as np
from xgboost import XGBClassifier
from bip324_traffic_ml.artifacts import new_directory, write_json, file_identity
from bip324_traffic_ml.features import feature_frame
from bip324_traffic_ml.training.data import load_datasets
from run import ROOT, OUTPUT, CANDIDATES, score


def main():
    selection_file = OUTPUT/'selection.json'
    selection_before = file_identity(selection_file,checksum=True)
    selection = json.loads(selection_file.read_text())
    frame = load_datasets([ROOT/'data-shared-delay-v1'])
    results = {}
    with new_directory(OUTPUT.with_name(OUTPUT.name+'-diagnostic')) as target:
        for name in CANDIDATES:
            folder = OUTPUT/name
            model = XGBClassifier()
            model.load_model(folder/'model.json'); model.set_params(n_jobs=4,device='cpu')
            classes = json.loads((folder/'class_labels.json').read_text())
            predictions = np.asarray(classes)[model.predict_proba(feature_frame(frame)).argmax(axis=1)]
            results[name] = score(frame,predictions,target/name,classes,{'candidate':name,'selection_locked':True})
            print('[diagnostic]',name,results[name]['transport']['flow_detection'],flush=True)
        assert selection_before == file_identity(selection_file,checksum=True)
        write_json(target/'summary.json',{
            'selected_by_internal_validation': selection['selected'], 'candidates':results,
            'policy':'Exploratory comparison on previously inspected shared-delay-001; '
                     'selection already locked and not changed. Not an untouched external benchmark.',
        })


if __name__ == '__main__':
    main()
