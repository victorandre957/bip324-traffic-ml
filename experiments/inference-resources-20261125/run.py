"""Measure frozen-model inference over every unique prepared run, in isolated processes.

No fitting, capture generation, labels as features, or original artifact writes.
This measures prepared CSV -> features/context -> class scores, not PCAP extraction.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CASES = {"xgboost-cpu-1": ("xgboost", "cpu", 1),
         "xgboost-cpu-6": ("xgboost", "cpu", 6),
         "cnn-cpu-6": ("cnn", "cpu", 6),
         "cnn-cuda-6": ("cnn", "cuda", 6)}


def rss_mib():
    fields = Path("/proc/self/statm").read_text().split()
    return int(fields[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20


class Meter:
    def __init__(self, gpu):
        self.current = "startup"
        self.phases = {}
        self.samples = []
        self.stop = threading.Event()
        self.started = time.perf_counter()
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()
        self.gpu_thread = None
        if gpu:
            self.gpu_thread = threading.Thread(target=self.gpu_sample, daemon=True)
            self.gpu_thread.start()

    def sample(self):
        while not self.stop.is_set():
            phase = self.current
            value = rss_mib()
            self.samples.append({"elapsed_s": time.perf_counter()-self.started,
                                 "phase": phase, "rss_mib": value})
            self.stop.wait(.05)

    def gpu_sample(self):
        while not self.stop.is_set():
            phase = self.current
            try:
                result = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw",
                    "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
                if result.returncode == 0:
                    values = [float(x.strip()) for x in result.stdout.splitlines()[0].split(",")]
                    self.samples.append({"elapsed_s": time.perf_counter()-self.started,
                        "phase": phase, "gpu_util_percent": values[0],
                        "device_memory_mib": values[1], "device_power_w": values[2]})
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass
            self.stop.wait(.5)

    @contextmanager
    def phase(self, name):
        self.current = name
        start, cpu = time.perf_counter(), time.process_time()
        try:
            yield
        finally:
            entry = self.phases.setdefault(name, {"wall_seconds": 0., "cpu_seconds": 0.})
            entry["wall_seconds"] += time.perf_counter()-start
            entry["cpu_seconds"] += time.process_time()-cpu
            self.current = "between"

    def finish(self):
        self.stop.set()
        self.thread.join()
        if self.gpu_thread:
            self.gpu_thread.join()
        for name, entry in self.phases.items():
            samples = [s for s in self.samples if s["phase"] == name]
            entry["mean_cpu_cores"] = entry["cpu_seconds"] / entry["wall_seconds"]
            entry["peak_sampled_rss_mib"] = max((s.get("rss_mib", 0) for s in samples), default=0)
            gpu = [s["gpu_util_percent"] for s in samples if "gpu_util_percent" in s]
            if gpu:
                entry["sampled_gpu_util_mean_percent"] = sum(gpu)/len(gpu)
                entry["sampled_gpu_util_peak_percent"] = max(gpu)
                entry["gpu_samples"] = len(gpu)


def worker(case, output):
    architecture, device, threads = CASES[case]
    meter = Meter(device == "cuda")
    start, cpu_start = time.perf_counter(), time.process_time()
    with meter.phase("imports_model_warmup"):
        import numpy as np
        import pandas as pd
        from bip324_traffic_ml.features import FEATURE_COLUMNS, feature_frame
        from bip324_traffic_ml.artifacts import environment, file_identity, write_json
        model_dir = ROOT / "models" / f"steady-update-20261124-mixed_full-{architecture}"
        classes = json.loads((model_dir/"class_labels.json").read_text())
        columns = json.loads((model_dir/"feature_columns.json").read_text())
        assert columns == list(FEATURE_COLUMNS)
        if architecture == "xgboost":
            from xgboost import XGBClassifier
            model = XGBClassifier()
            model.load_model(model_dir/"model.json")
            model.set_params(n_jobs=threads, device="cpu")
            model.predict_proba(pd.DataFrame(np.zeros((1024,len(columns)),dtype=np.float32), columns=columns))
            details = {"boosting_rounds": model.get_booster().num_boosted_rounds(),
                       "trees": len(model.get_booster().get_dump())}
            model_path = model_dir/"model.json"
        else:
            import torch
            from bip324_traffic_ml.training.temporal import TemporalCNN, neighbor_indices
            torch.set_num_threads(threads)
            if device == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable; this case must not silently fall back to CPU")
            ckpt = torch.load(model_dir/"model.pt", map_location="cpu", weights_only=True)
            model = TemporalCNN(len(columns),len(classes),ckpt["channels"]).to(device)
            model.load_state_dict(ckpt["model_state"])
            model.eval()
            with torch.inference_mode():
                model(torch.zeros((1024,9,len(columns)),device=device))
            if device == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            details = {"parameters": sum(p.numel() for p in model.parameters())}
            model_path = model_dir/"model.pt"
    model_identity = file_identity(model_path, checksum=True)
    inputs = [ROOT / p for p in json.loads((ROOT/"experiments/steady-update-20261124/dataset_inputs.json").read_text())]
    identities = [file_identity(p) for p in inputs]
    all_counts = np.zeros(len(classes),dtype=np.int64)
    digest = hashlib.sha256()
    per_run = []
    for index, path in enumerate(inputs):
        with meter.phase("csv_read_sort"):
            frame = pd.read_csv(path)
            frame = frame.sort_values(["run_id","flow_id","bucket_index"],kind="stable").reset_index(drop=True)
        with meter.phase("features_context"):
            features = feature_frame(frame)
            n = len(frame)
            flow_count = len(frame[["run_id","flow_id"]].drop_duplicates())
            if architecture == "cnn":
                values = features.to_numpy(dtype=np.float32)
                values = np.sign(values)*np.log1p(np.abs(values))
                values = np.clip((values-np.asarray(ckpt["normalization_mean"],dtype=np.float32))/np.asarray(ckpt["normalization_scale"],dtype=np.float32),-8,8)
                values = np.vstack([values,np.zeros((1,len(columns)),dtype=np.float32)])
                neighbors = neighbor_indices(frame,ckpt["context_radius_buckets"])
        begin = time.perf_counter()
        with meter.phase("classification"):
            guesses = []
            for offset in range(0,n,1024):
                if architecture == "xgboost":
                    probabilities = model.predict_proba(features.iloc[offset:offset+1024])
                    guesses.append(probabilities.argmax(axis=1))
                else:
                    with torch.inference_mode():
                        x = torch.from_numpy(values[neighbors[offset:offset+1024]]).to(device)
                        guesses.append(model(x).softmax(dim=1).argmax(dim=1).cpu().numpy())
            if architecture == "cnn" and device == "cuda":
                torch.cuda.synchronize()
        elapsed = time.perf_counter()-begin
        with meter.phase("prediction_summary"):
            predicted = np.concatenate(guesses).astype(np.int32)
            all_counts += np.bincount(predicted,minlength=len(classes))
            digest.update(predicted.tobytes())
            per_run.append({"dataset": str(path.relative_to(ROOT)), "windows": n,
                            "flows": flow_count,"csv_bytes":path.stat().st_size,
                            "classification_seconds":elapsed})
        print(f"[{case}] {index+1}/{len(inputs)}; {n:,} windows; {elapsed:.2f}s inference",flush=True)
        del frame, features, guesses, predicted
        if architecture == "cnn":
            del values, neighbors
    overall_wall = time.perf_counter()-start
    overall_cpu = time.process_time()-cpu_start
    meter.finish()
    assert identities == [file_identity(p) for p in inputs]
    assert model_identity == file_identity(model_path,checksum=True)
    windows = sum(x["windows"] for x in per_run)
    gpu_memory = None
    if architecture == "cnn" and device == "cuda":
        gpu_memory = {"torch_peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20,
                      "torch_peak_reserved_mib":torch.cuda.max_memory_reserved()/2**20,
                      "device":torch.cuda.get_device_name()}
    result = {"case":case,"threads":threads,"batch_size":1024,"architecture":architecture,
        "device":device,"scope":"all unique prepared datasets, including training/test/ambiguous windows; resource benchmark, not accuracy evaluation",
        "excluded_costs":["PCAP decoding","flow extraction","feature extraction from packets","prediction CSV output","training"],
        "datasets":len(inputs),"windows":windows,"flows":sum(x["flows"] for x in per_run),
        "csv_bytes":sum(x["csv_bytes"] for x in per_run),
        "wall_seconds":overall_wall,"cpu_seconds":overall_cpu,"mean_cpu_cores":overall_cpu/overall_wall,
        "peak_process_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        "windows_per_second_classification":windows/meter.phases["classification"]["wall_seconds"],
        "windows_per_second_prepared_pipeline":windows/overall_wall,
        "gpu_memory":gpu_memory,"phases":meter.phases,"per_run":per_run,
        "predicted_counts":dict(zip(classes,map(int,all_counts))),"prediction_digest":digest.hexdigest(),
        "model_details":details,"model_source":model_identity,"dataset_sources":identities,
        "cpu_model":next((line.split(":",1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),None),
        "logical_cpus":os.cpu_count(),"environment":environment()}
    write_json(output/"results.json",result)
    with (output/"telemetry.csv").open("w") as stream:
        writer=csv.DictWriter(stream,fieldnames=["elapsed_s","phase","rss_mib","gpu_util_percent","device_memory_mib","device_power_w"])
        writer.writeheader();writer.writerows(meter.samples)
    print(f"[done] {case}: {windows:,} windows / {overall_wall:.2f}s overall",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",choices=list(CASES)+["all"],default="all")
    parser.add_argument("--worker",action="store_true")
    args=parser.parse_args()
    base=ROOT/"artifacts/benchmarks/inference-resources-20261125"
    if args.worker:
        from bip324_traffic_ml.artifacts import new_directory
        with new_directory(base/args.case) as output:
            worker(args.case,output)
        return
    selected=CASES if args.case=="all" else [args.case]
    for case in selected:
        if (base/case/"results.json").exists():
            print("[skip]",case,flush=True);continue
        threads=CASES[case][2]
        env={**os.environ,"OMP_NUM_THREADS":str(threads),"MKL_NUM_THREADS":str(threads),"OPENBLAS_NUM_THREADS":str(threads)}
        subprocess.run([sys.executable,str(Path(__file__).resolve()),"--worker","--case",case],env=env,check=True)


if __name__=="__main__":
    main()
