"""Single-pass PCAP replay: decode, separate flows, close windows, infer in one loop."""
import argparse
from collections import Counter
import csv
import importlib.util
import json
import math
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np

from causal import COLUMNS, Predictor, trailing_context
from stream import WindowStream
from bip324_traffic_ml.artifacts import new_directory, write_json, file_identity, environment
from bip324_traffic_ml.capture.pcap import PcapReader
from bip324_traffic_ml.capture.extract import timestamp_order

ROOT=Path(__file__).resolve().parents[2]
CASES={'xgboost-cpu-1':('xgboost','cpu',1),'cnn-cpu-1':('cnn','cpu',1),'cnn-cpu-6':('cnn','cpu',6),'cnn-cuda-6':('cnn','cuda',6),
       'paired-cpu-cuda':('both','cuda',6)}


class DualPredictor:
    """One packet/feature pass, two separately timed frozen classifiers."""
    architecture='cnn'

    def __init__(self):
        self.xgb=Predictor(ROOT/'models/online-causal-20261125-xgboost','cpu',1)
        self.cnn=Predictor(ROOT/'models/online-causal-20261125-cnn','cuda',6)
        self.classes=self.cnn.classes
        assert self.classes==self.xgb.classes
        self.normalize=self.cnn.normalize
        self.reset()

    def reset(self):
        self.times={k:{'wall_seconds':0.,'cpu_seconds':0.} for k in ['xgboost','cnn']}
        self.counts={k:Counter() for k in ['xgboost','cnn']}

    def predict(self,values,contexts):
        for name,predictor in [('xgboost',self.xgb),('cnn',self.cnn)]:
            start,cpu=time.perf_counter(),time.process_time()
            guesses=predictor.predict(values,contexts)
            self.times[name]['wall_seconds']+=time.perf_counter()-start
            self.times[name]['cpu_seconds']+=time.process_time()-cpu
            self.counts[name].update(map(int,guesses))
        return guesses


def inventory():
    result=[];missing=[]
    paths=json.loads((ROOT/'experiments/steady-update-20261124/dataset_inputs.json').read_text())
    for relative in paths:
        summary=json.loads((ROOT/relative).with_name('preparation_summary.json').read_text())
        p=Path(summary['lab_dir'])/'isp-capture.pcap'
        if p.is_file():result.append({'dataset':str(Path(relative).parent),'pcap':str(p)})
        else:missing.append(str(Path(relative).parent))
    return result,missing


def run_file(source,predictor,paced_seconds=0,audit=False):
    engine=WindowStream()
    reader=PcapReader(Path(source['pcap']))
    pending=[];counts=Counter();prediction_delays=[];packet_lags=[];batch_sizes=[]
    audit_rows=[]
    first=None;last=None;wall_start=None
    inference_seconds=0.;batches=0

    def flush():
        nonlocal inference_seconds,batches
        if not pending:return
        start=time.perf_counter()
        values=np.stack([r['values'] for r in pending])
        context=np.stack([r['context'] for r in pending]) if predictor.architecture=='cnn' else None
        guesses=predictor.predict(values,context)
        inference_seconds+=time.perf_counter()-start;batches+=1
        batch_sizes.append(len(pending))
        counts.update(map(int,guesses))
        if paced_seconds:
            done=time.perf_counter()-wall_start
            prediction_delays.extend(done-(r['timestamp']+.25-first) for r in pending)
        pending.clear()

    def accept(row):
        if predictor.architecture=='cnn':
            state=row['state'];index=row['bucket_index']
            normalized=predictor.normalize(row['values'])
            state.context.append((index,normalized))
            row['context']=trailing_context(state.context,index)
        if audit:
            audit_rows.append((row['flow_id'],row['bucket_index'],row['values'].copy(),
                               row['context'].copy() if 'context' in row else None))
        pending.append(row)
        if len(pending)>=1024:flush()

    def pace(capture_time):
        if paced_seconds:
            target=wall_start+capture_time-first+1.
            remaining=target-time.perf_counter()
            if remaining>0:time.sleep(remaining)

    def timers_until(capture_time):
        # Known deadlines fire even with no arriving packet: idle traffic must
        # not postpone window closure or wait indefinitely to fill a batch.
        while True:
            next_window=engine.timers[0][0] if engine.timers else math.inf
            batch_deadline=pending[0]['ready_at']+.25 if pending else math.inf
            deadline=min(next_window,batch_deadline)
            if not math.isfinite(deadline) or deadline>capture_time:break
            pace(deadline)
            for row in engine.due(deadline):accept(row)
            if pending and pending[0]['ready_at']+.25<=deadline:flush()

    started=time.perf_counter();cpu=time.process_time()
    for packet in timestamp_order(reader.packets(),reader.counts):
        if first is None:
            first=packet.timestamp;wall_start=time.perf_counter()
        if paced_seconds and packet.timestamp-first>paced_seconds:break
        last=packet.timestamp
        timers_until(packet.timestamp)
        if paced_seconds:
            # Fixed one-second reorder allowance is counted as decision latency.
            target=wall_start+packet.timestamp-first+1.
            remaining=target-time.perf_counter()
            if remaining>0:time.sleep(remaining)
            if engine.stats['packets']%64==0:
                packet_lags.append(max(0.,time.perf_counter()-target))
        for row in engine.due(packet.timestamp):accept(row)
        for row in engine.add(packet):accept(row)
    if first is None:raise ValueError('empty capture')
    if not paced_seconds:
        for row in engine.due(math.inf):accept(row)
    else:
        timers_until(last)
    flush()
    wall=time.perf_counter()-started
    cpu_seconds=time.process_time()-cpu
    stats=dict(engine.stats)
    stats.update({'pcap':source['pcap'],'dataset':source['dataset'],'wall_seconds':wall,
        'cpu_seconds':cpu_seconds,'capture_span_seconds':last-first,
        'pcap_file_bytes':Path(source['pcap']).stat().st_size,'inference_seconds':inference_seconds,
        'batches':batches,'mean_batch_size':float(np.mean(batch_sizes)),
        'packet_records_read':reader.counts['records'],'predicted_counts':dict(counts),
        'windows_per_second':engine.stats['windows']/wall,
        'packets_per_second':engine.stats['packets']/wall,
        'capture_seconds_per_wall_second':(last-first)/wall,
        'session_key_entries':len(engine.sessions),'parser_counts':dict(reader.counts)})
    if prediction_delays:
        stats['decision_latency_from_window_end_seconds']={str(q):float(np.quantile(prediction_delays,q)) for q in [.5,.95,.99,1.]}
        stats['sampled_input_lag_seconds']={str(q):float(np.quantile(packet_lags,q)) for q in [.5,.95,.99,1.]}
    if audit:
        import pandas as pd
        from bip324_traffic_ml.features import feature_frame
        original=pd.read_csv(ROOT/source['dataset']/'event_samples.csv')
        expected=feature_frame(original).loc[:,list(COLUMNS)].to_numpy(dtype=np.float32)
        if predictor.architecture=='cnn':
            from causal import trailing_indices
            normalized=predictor.normalize(expected)
            normalized=np.vstack([normalized,np.zeros((1,len(COLUMNS)),dtype=np.float32)])
            expected_neighbors=trailing_indices(original)
        lookup={(str(row.flow_id),int(row.bucket_index)):i for i,row in enumerate(original.itertuples())}
        differences=[];matched=0
        for flow,bucket,values,context in audit_rows:
            i=lookup.get((flow,bucket))
            if i is None:continue
            matched+=1
            if not np.allclose(values,expected[i],rtol=2e-5,atol=1e-4):
                diffs=np.flatnonzero(~np.isclose(values,expected[i],rtol=2e-5,atol=1e-4))
                if len(differences)<20:differences.append({'flow':flow,'bucket':bucket,'features':[COLUMNS[j] for j in diffs], 'actual':values[diffs].tolist(),'expected':expected[i,diffs].tolist()})
            if context is not None and not np.allclose(context,normalized[expected_neighbors[i]],rtol=2e-5,atol=1e-4):
                if len(differences)<20:differences.append({'flow':flow,'bucket':bucket,'features':['cnn_context']})
        stats['feature_audit']={'matched_windows':matched,'generated_windows':len(audit_rows),'examples_of_mismatches':differences}
        if differences:raise ValueError(json.dumps(stats['feature_audit']))
        if matched!=len(audit_rows):raise ValueError('replay includes unmatched flow/windows: '+json.dumps(stats['feature_audit'])+' '+json.dumps(engine.stats))
    return stats


def worker(case,mode):
    architecture,device,threads=CASES[case]
    spec=importlib.util.spec_from_file_location('resource_meter',ROOT/'experiments/inference-resources-20261125/run.py')
    meter_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(meter_module)
    meter=meter_module.Meter(device=='cuda')
    sources,missing=inventory()
    if mode in ('paced','audit'):
        sources=[s for s in sources if Path(s['dataset']).name=='ml-steady-v1-006']
    if not sources:raise ValueError('no source PCAPs available')
    destination=ROOT/'artifacts/benchmarks/online-resources-20261125'/mode/case
    with new_directory(destination) as output:
        with meter.phase('model_load_warmup'):
            predictor=(DualPredictor() if architecture=='both' else
                       Predictor(ROOT/'models'/f'online-causal-20261125-{architecture}',device,threads))
            zeros=np.zeros((1024,len(COLUMNS)),dtype=np.float32)
            predictor.predict(zeros,np.zeros((1024,9,len(COLUMNS)),dtype=np.float32) if architecture in ('cnn','both') else None)
            if architecture=='both':predictor.reset()
        results=[]
        for i,source in enumerate(sources):
            print('[replay]',mode,case,i+1,'/',len(sources),source['dataset'],flush=True)
            identity=file_identity(Path(source['pcap']))
            with meter.phase('packet_to_prediction'):
                result=run_file(source,predictor,60 if mode=='paced' else 0,audit=mode=='audit')
            assert identity==file_identity(Path(source['pcap']))
            results.append(result)
            write_json(output/'progress.json',{'completed':len(results),'total':len(sources),
                'pcap_bytes_completed':sum(r['pcap_file_bytes'] for r in results),
                'packets':sum(r['packets'] for r in results),
                'windows':sum(r['windows'] for r in results),
                'processing_seconds':sum(r['wall_seconds'] for r in results),
                'rss_mib':meter_module.rss_mib()})
            print('[replay-done]',result['packets'],'packets',round(result['wall_seconds'],2),'s',flush=True)
        meter.finish()
        metadata={'mode':mode,'case':case,'threads':threads,'device':device,
            'sources_missing_raw_pcaps':missing,'sources':results,'phases':meter.phases,
            'peak_process_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
            'reorder_delay_seconds':1.,'batch_max_wait_capture_seconds':.25,
            'idle_timeout_seconds':3600,'feature_schema':'causal-windows-v1',
            'scope':'single-pass packet decoding, flow separation, causal windows and inference; no pre-extracted inference inputs',
            'paced_prefix_seconds':60 if mode=='paced' else None,
            'environment':environment(),'logical_cpus':__import__('os').cpu_count()}
        if architecture=='both':
            metadata['classifier_times']=predictor.times
            metadata['classifier_counts']={k:dict(v) for k,v in predictor.counts.items()}
        if device=='cuda':
            import torch
            metadata['torch_peak_allocated_mib']=torch.cuda.max_memory_allocated()/2**20
            metadata['torch_peak_reserved_mib']=torch.cuda.max_memory_reserved()/2**20
        write_json(output/'results.json',metadata)
        with (output/'telemetry.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=['elapsed_s','phase','rss_mib','gpu_util_percent','device_memory_mib','device_power_w'])
            w.writeheader();w.writerows(meter.samples)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=list(CASES)+['all'],default='all')
    parser.add_argument('--mode',choices=['audit','paced','throughput'],default='throughput')
    parser.add_argument('--worker',action='store_true')
    args=parser.parse_args()
    if args.worker:worker(args.case,args.mode);return
    import os
    for case in ['xgboost-cpu-1','cnn-cpu-1','cnn-cpu-6','cnn-cuda-6'] if args.case=='all' else [args.case]:
        if (ROOT/'artifacts/benchmarks/online-resources-20261125'/args.mode/case/'results.json').exists():
            print('[skip]',args.mode,case,flush=True);continue
        env={**os.environ,'OMP_NUM_THREADS':str(CASES[case][2]),'MKL_NUM_THREADS':str(CASES[case][2]),'OPENBLAS_NUM_THREADS':str(CASES[case][2])}
        subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker','--case',case,'--mode',args.mode],env=env,check=True)


if __name__=='__main__':main()
