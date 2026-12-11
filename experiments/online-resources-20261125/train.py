"""Refit both architectures using only information available at window closure."""
import argparse
import importlib.util
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd

from causal import COLUMNS, SCHEMA, trailing_indices
from bip324_traffic_ml.artifacts import new_directory, write_json, file_identity
from bip324_traffic_ml.features import feature_frame
from bip324_traffic_ml.training.data import load_datasets, split_runs

ROOT=Path(__file__).resolve().parents[2]
PLAN=json.loads((ROOT/"experiments/steady-update-20261124/plan.json").read_text())
TESTS=PLAN["old_test_runs"]+PLAN["steady_test_runs"]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda",choices=["cpu","cuda"])
    parser.add_argument("--architecture",default="both",choices=["both","xgboost","cnn"])
    args=parser.parse_args()
    architectures=["xgboost","cnn"] if args.architecture=="both" else [args.architecture]
    paths=[ROOT/p for p in json.loads((ROOT/"experiments/steady-update-20261124/dataset_inputs.json").read_text())]
    identities=[file_identity(p) for p in paths]
    frame=load_datasets(paths)
    split=split_runs(frame,TESTS)
    features=feature_frame(frame).loc[:,list(COLUMNS)]
    classes=sorted(frame.iloc[split.train].label_activity.unique())
    labels=pd.Categorical(frame.label_activity,categories=classes).codes.astype(np.int64)
    counts=np.bincount(labels[split.train],minlength=len(classes))
    target=np.flatnonzero(frame.run_id.isin(TESTS))
    spec=importlib.util.spec_from_file_location("diagnostic",ROOT/"experiments/handshake-dependence-20261121/run.py")
    diagnostic=importlib.util.module_from_spec(spec);spec.loader.exec_module(diagnostic)
    cohorts=[("previous_profiles",PLAN["old_test_runs"]),("steady",PLAN["steady_test_runs"]),("combined",TESTS)]
    for architecture in architectures:
        dest=ROOT/"models"/f"online-causal-20261125-{architecture}"
        if dest.exists():
            print("[skip]",dest,flush=True);continue
        with new_directory(dest) as output:
            metadata={"feature_schema":SCHEMA,"feature_columns":list(COLUMNS),"classes":classes,
                "architecture":architecture,"training_runs":split.training_runs,"test_runs":TESTS,
                "training_windows":len(split.train),"test_windows":len(split.test),
                "representation":"no future windows, opening summaries or completed-flow totals; CNN current plus previous eight buckets",
                "configuration":{"threads":6,"seed":42,"epochs":32,"batch_size":1024},"dataset_sources":identities}
            if architecture=="xgboost":
                from xgboost import XGBClassifier
                model=XGBClassifier(n_estimators=400,max_depth=5,learning_rate=.05,subsample=.8,
                    colsample_bytree=.8,min_child_weight=2,reg_lambda=1.,objective="multi:softprob",
                    num_class=len(classes),eval_metric="mlogloss",random_state=42,n_jobs=6)
                weights=np.minimum(len(split.train)/(len(classes)*counts[labels[split.train]]),20)
                print("[fit] causal xgboost",len(split.train),"windows",flush=True)
                model.fit(features.iloc[split.train],labels[split.train],sample_weight=weights)
                probabilities=model.predict_proba(features.iloc[target])
                model.save_model(output/"model.json")
            else:
                import torch
                from bip324_traffic_ml.training.temporal import TemporalCNN,_normalise
                torch.set_num_threads(6);torch.manual_seed(42)
                if args.device=="cuda":torch.cuda.manual_seed_all(42)
                torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
                normalized,means,scales=_normalise(features.to_numpy(dtype=np.float32),split.train)
                neighbors=trailing_indices(frame)
                model=TemporalCNN(len(COLUMNS),len(classes),96).to(args.device)
                optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-3)
                weights=np.minimum(len(split.train)/(len(classes)*counts),20).astype(np.float32)
                criterion=torch.nn.CrossEntropyLoss(weight=torch.from_numpy(weights).to(args.device))
                rng=np.random.default_rng(42);history=[]
                for epoch in range(32):
                    start=time.perf_counter();model.train();total=0.
                    shuffled=rng.permutation(split.train)
                    for offset in range(0,len(shuffled),1024):
                        batch=shuffled[offset:offset+1024]
                        x=torch.from_numpy(normalized[neighbors[batch]]).to(args.device)
                        y=torch.from_numpy(labels[batch]).to(args.device)
                        optimizer.zero_grad(set_to_none=True)
                        loss=criterion(model(x),y);loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                        optimizer.step();total+=float(loss.detach())*len(batch)
                    history.append(total/len(split.train))
                    print(f"[fit] causal cnn {epoch+1}/32 loss={history[-1]:.5f} seconds={time.perf_counter()-start:.1f}",flush=True)
                model.eval();parts=[]
                with torch.inference_mode():
                    for offset in range(0,len(target),1024):
                        x=torch.from_numpy(normalized[neighbors[target[offset:offset+1024]]]).to(args.device)
                        parts.append(model(x).softmax(dim=1).cpu().numpy())
                probabilities=np.concatenate(parts)
                torch.save({"model_state":model.cpu().state_dict(),"mean":means.tolist(),"scale":scales.tolist(),"feature_schema":SCHEMA},output/"model.pt")
                metadata["loss"]=history
                del normalized,neighbors
            write_json(output/"manifest.json",metadata)
            evaluation=output/"evaluation";evaluation.mkdir()
            diagnostic.save_evaluations(frame.iloc[target],np.asarray(classes)[probabilities.argmax(axis=1)],classes,evaluation,
                {"condition":"causal-online","architecture":architecture},cohorts)
            assert identities==[file_identity(p) for p in paths]
        print("[done]",architecture,flush=True)


if __name__=="__main__":main()
