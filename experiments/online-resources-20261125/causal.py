"""Causal representation and frozen predictors, isolated from the offline pipeline."""
import json
from pathlib import Path
import numpy as np

from bip324_traffic_ml.features import FEATURE_COLUMNS, feature_frame

EXCLUDED = {"bytes_total_lead_1", "bytes_total_lead_2", "bytes_total_lead_4",
    "duration_seconds", "packet_count", "payload_packet_count", "entropy_first_payloads",
    "first_payload_a_to_b", "first_payload_b_to_a", "initial_flight_a_to_b", "initial_flight_b_to_a"}
COLUMNS = tuple(c for c in FEATURE_COLUMNS if c not in EXCLUDED)
SCHEMA = "causal-windows-v1"


def trailing_indices(frame):
    """Current and preceding eight *time buckets*, zero padding absent buckets."""
    from bip324_traffic_ml.training.temporal import neighbor_indices
    return neighbor_indices(frame, 8)[:, :9]


def trailing_context(history,index):
    """Match the training adjacency/gap mask, including gaps in nonempty rows."""
    entries=list(history)
    result=[]
    for offset in range(-8,1):
        position=len(entries)-1+offset
        if position>=0 and entries[position][0]==index+offset:
            result.append(entries[position][1])
        else:
            result.append(np.zeros(len(COLUMNS),dtype=np.float32))
    return np.stack(result)


class Predictor:
    def __init__(self, model_dir, device="cpu", threads=6):
        self.metadata=json.loads((model_dir/"manifest.json").read_text())
        assert self.metadata["feature_schema"]==SCHEMA
        assert self.metadata["feature_columns"]==list(COLUMNS)
        self.classes=self.metadata["classes"]
        self.architecture=self.metadata["architecture"]
        self.device=device
        if self.architecture=="xgboost":
            from xgboost import XGBClassifier
            self.model=XGBClassifier()
            self.model.load_model(model_dir/"model.json")
            self.model.set_params(n_jobs=threads,device="cpu")
        else:
            import torch
            from bip324_traffic_ml.training.temporal import TemporalCNN
            torch.set_num_threads(threads)
            if device=="cuda" and not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable")
            checkpoint=torch.load(model_dir/"model.pt",map_location="cpu",weights_only=True)
            self.model=TemporalCNN(len(COLUMNS),len(self.classes),96).to(device)
            self.model.load_state_dict(checkpoint["model_state"])
            self.model.eval()
            self.mean=np.array(checkpoint["mean"],dtype=np.float32)
            self.scale=np.array(checkpoint["scale"],dtype=np.float32)

    def normalize(self, values):
        return np.clip((np.sign(values)*np.log1p(np.abs(values))-self.mean)/self.scale,-8,8)

    def predict(self, values, contexts=None):
        if self.architecture=="xgboost":
            import pandas as pd
            return self.model.predict_proba(pd.DataFrame(values,columns=COLUMNS)).argmax(axis=1)
        import torch
        with torch.inference_mode():
            x=torch.from_numpy(contexts).to(self.device)
            return self.model(x).softmax(dim=1).argmax(dim=1).cpu().numpy()
