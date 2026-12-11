"""Small frozen-model timing sensitivity experiment, not a TCP/WAN simulation."""
from collections import Counter,defaultdict
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd

from bip324_traffic_ml.artifacts import new_directory,write_json,file_identity
from bip324_traffic_ml.capture.pcap import PcapReader
from bip324_traffic_ml.capture.extract import Flow,timestamp_order
from bip324_traffic_ml.features import build_windows,feature_frame
from bip324_traffic_ml.labeling import label_windows
from bip324_traffic_ml.explanation.permutation import _model_inputs,PermutationConfig

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/online-resources-20261125'))
from causal import COLUMNS,Predictor,trailing_indices

DATA=ROOT/'data/ml-steady-v1-006'
OUTPUT=ROOT/'artifacts/experiments/timing-sensitivity-20261126'
SEED=20261126


def collect(pcap,seconds=300):
 reader=PcapReader(pcap);current={};sessions=Counter();packets=defaultdict(list);first=None
 for p in timestamp_order(reader.packets(),reader.counts):
  if first is None:first=p.timestamp
  if p.timestamp-first>seconds:break
  key=(p.protocol,*sorted((p.src,p.dst)));f=current.get(key)
  if f is None or (p.protocol=='TCP' and p.flags&2 and p.src in f.syns and p.sequence not in f.syns[p.src]):
   f=Flow(key,sessions[key],p.timestamp,p.timestamp);sessions[key]+=1;current[key]=f
  if p.flags&2:f.syns.setdefault(p.src,set()).add(p.sequence)
  packets[f.flow_id].append(p)
 return packets,first


def transform(packets,variant):
 clocks={};flows=[]
 for fid,source in packets.items():
  rng=random.Random(int.from_bytes(hashlib.sha256(f'{SEED}:{fid}'.encode()).digest(),'big'))
  base=rng.uniform(5,40) if variant=='mild' else rng.uniform(5,150)
  offset=10. if variant=='shift-control' else 0.
  points=[];offsets=[];previous_direction=None;previous_payload=None;changed=[]
  for p in source:
   if variant in ('mild','wide') and p.payload_size:
    direction=(p.src,p.dst)
    if direction!=previous_direction or previous_payload is None or p.timestamp-previous_payload>.25:
     offset+=max(.001,rng.uniform(.8,1.2)*base/1000)
     points.append(p.timestamp);offsets.append(offset)
    previous_direction=direction;previous_payload=p.timestamp
   changed.append(replace(p,timestamp=p.timestamp+offset))
  # IDs/session grouping are inherited, never discovered using a label.
  key=(source[0].protocol,*sorted((source[0].src,source[0].dst)))
  flow=Flow(key,0,changed[0].timestamp,changed[0].timestamp)
  # Session ordinal is encoded by fid; preserve it as a join key separately.
  for p in changed:flow.add(p,.25)
  clocks[fid]=(np.asarray(points),np.asarray(offsets),10. if variant=='shift-control' else 0.)
  flows.append((fid,flow))
 return flows,clocks


def map_time(fid,t,clocks):
 points,offsets,constant=clocks[fid]
 i=np.searchsorted(points,t,side='right')-1
 return t+(float(offsets[i]) if i>=0 else constant)


def infer(frame,name):
 arch=name.split('-')[-1]
 if name.startswith('offline'):
  directory=ROOT/'models'/f'steady-update-20261124-mixed_full-{arch}'
  inputs,predict,_,_=_model_inputs(directory,frame,np.arange(len(frame)),PermutationConfig(device='cpu',threads=2))
  return predict(inputs),directory
 directory=ROOT/'models'/f'online-causal-20261125-{arch}'
 model=Predictor(directory,'cpu',2);features=feature_frame(frame).loc[:,list(COLUMNS)].to_numpy(dtype=np.float32)
 if arch=='cnn':
  normalized=model.normalize(features)
  normalized=np.vstack([normalized,np.zeros((1,len(COLUMNS)),dtype=np.float32)])
  neighbors=trailing_indices(frame)
 guesses=[]
 for i in range(0,len(frame),1024):
  contexts=normalized[neighbors[i:i+1024]] if arch=='cnn' else None
  guesses.append(model.predict(features[i:i+1024],contexts))
 return np.asarray(model.classes)[np.concatenate(guesses)],directory


def main():
 source=Path(json.loads((DATA/'preparation_summary.json').read_text())['lab_dir'])/'isp-capture.pcap'
 source_identity=file_identity(source)
 packets,start=collect(source)
 original_flows=pd.read_csv(DATA/'flow_samples.csv')
 logs=pd.read_csv(DATA/'log_flow_pairing.csv')
 sessions=pd.read_csv(DATA/'connection_flow_pairing.csv')
 logs=logs[logs.flow_id.isin(packets)&logs.pairing_status.eq('matched')&logs.timestamp.between(start,start+300)].copy()
 baselines={};records=[];models={};feature_control=None
 with new_directory(OUTPUT) as output:
  for variant in ['baseline','shift-control','mild','wide']:
   folder=output/variant;folder.mkdir()
   flows,clocks=transform(packets,variant)
   static=[];timeline=[]
   for fid,flow in flows:
    row=flow.feature_row('ml-steady-v1-006');row['flow_id']=fid;static.append(row)
    for row in flow.timeline('ml-steady-v1-006',.25):row['flow_id']=fid;timeline.append(row)
   observations=build_windows('ml-steady-v1-006',pd.DataFrame(timeline),pd.DataFrame(static))
   transformed_logs=logs.copy()
   transformed_logs['timestamp']=[map_time(str(r.flow_id),float(r.timestamp),clocks) for r in logs.itertuples()]
   frame=label_windows(observations,original_flows,transformed_logs,sessions)
   frame=frame.sort_values(['run_id','flow_id','bucket_index']).reset_index(drop=True)
   frame.to_csv(folder/'observations-and-labels.csv',index=False)
   features=feature_frame(frame).to_numpy()
   if variant=='baseline':feature_control=features.copy()
   if variant=='shift-control':np.testing.assert_allclose(features,feature_control,rtol=0,atol=0)
   for name in ['offline-xgboost','offline-cnn','causal-xgboost','causal-cnn']:
    predicted,directory=infer(frame,name)
    model_file=directory/('model.json' if name.endswith('xgboost') else 'model.pt')
    identity=file_identity(model_file,checksum=True)
    if name in models:assert identity==models[name]
    models[name]=identity
    rows=frame[['flow_id','bucket_index','label_transport','label_activity']].copy()
    rows['predicted']=predicted
    voted=rows.groupby('flow_id').agg(positive_votes=('predicted',lambda x:int(x.ne('other').sum())),windows=('predicted','size'),truth=('label_transport','first'))
    voted['predicted_bitcoin']=voted.positive_votes*2>=voted.windows
    actual=voted.truth.eq('bitcoin_v2');known=voted.truth.isin(['bitcoin_v2','bitcoin_v1','other'])
    tp=int((voted.predicted_bitcoin&actual&known).sum());fp=int((voted.predicted_bitcoin&~actual&known).sum())
    fn=int((~voted.predicted_bitcoin&actual&known).sum());tn=int((~voted.predicted_bitcoin&~actual&known).sum())
    if variant=='baseline':baselines[name]=voted.predicted_bitcoin.copy()
    agreement=baselines[name].reindex(voted.index)
    assert agreement.notna().all() and len(agreement)==len(baselines[name])
    changes=int((agreement!=voted.predicted_bitcoin).sum())
    if variant=='shift-control':assert changes==0
    voted.to_csv(folder/f'{name}-flow-predictions.csv')
    rows.to_csv(folder/f'{name}-window-predictions.csv',index=False)
    records.append({'variant':variant,'model':name,'windows':len(frame),'flows':len(voted),'tp':tp,'fp':fp,'fn':fn,'tn':tn,'changed_connection_predictions':changes,'activity_counts':frame.label_activity.value_counts().to_dict()})
    print('[sensitivity]',variant,name,'tp/fp/fn/tn',tp,fp,fn,tn,'changed',changes,flush=True)
  assert source_identity==file_identity(source)
  write_json(output/'summary.json',{'source':source_identity,'source_dataset':str(DATA),'prefix_seconds':300,'seed':SEED,'models':models,'packet_count':sum(map(len,packets.values())),
   'method':'role-independent cumulative timing offsets at payload direction changes or gaps >250ms; mild base 5-40ms, wide 5-150ms; +/-20% per-flight variation. Pure global +10s control.',
   'limitations':'counterfactual timing stress, not TCP emulation; fixed session grouping; no changes to ACK generation, congestion control or bytes. Original label events warped per flow before rebucketing; activity populations can change. Prefix-only baseline is not the published whole-capture evaluation.',
   'records':records})
  pd.DataFrame([{k:v for k,v in row.items() if k!='activity_counts'} for row in records]).to_csv(output/'comparison.csv',index=False)


if __name__=='__main__':main()
