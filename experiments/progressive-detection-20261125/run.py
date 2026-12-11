"""Explore and hold out sequential Bitcoin-v2 blocking policies; no blog writes."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/online-resources-20261125'))
from causal import COLUMNS,Predictor,trailing_indices
from bip324_traffic_ml.features import feature_frame
from bip324_traffic_ml.capture.pcap import PcapReader
from bip324_traffic_ml.capture.extract import Flow,timestamp_order
from bip324_traffic_ml.artifacts import new_directory,write_json,file_identity
from bip324_traffic_ml.training.data import load_datasets
HERE=Path(__file__).resolve().parent
OUT=ROOT/'artifacts/evaluation/progressive-detection-20261125'
BASE=json.loads((ROOT/'experiments/steady-update-20261124/plan.json').read_text())
RUNS=BASE['old_test_runs']+BASE['steady_test_runs']
CALIBRATION=['ml-v2-coverage-009','ml-mainnet-v2-008','ml-mainnet-v2-009','ml-steady-v1-006','ml-steady-v1-010','ml-steady-v1-014']
PLAN={'calibration_runs':CALIBRATION,'evaluation_runs':[r for r in RUNS if r not in CALIBRATION],
 'seed':20261125,'thresholds':[.5,.8,.9,.95,.99,.999], 'minimum_windows':[1,3,5,10,20],
 'minimum_roundtrips':[0,1,2,3,5,10], 'snapshots':[1,2,3,5,10,20,50],
 'deadline_seconds':60,'target_fpr':.001,'target_recall':.95,
 'policy':'Select on calibration runs only: FPR<=0.1%, maximize recall, then minimize median detection age. Evaluate once on other six runs.',
 'roundtrip_definition':'two consecutive payload-direction runs, regardless of which endpoint begins; not RPC/message matching',
 'decision_clock':'closed 250ms windows only; scores accumulate over all observed windows, including ambiguous activity; no future inputs'}
PATHS=[ROOT/p for p in json.loads((ROOT/'experiments/steady-update-20261124/dataset_inputs.json').read_text()) if Path(p).parent.name in RUNS]


def scan(path):
 run=path.parent.name
 target=OUT/'turns'/run
 if target.exists():return
 source=Path(json.loads(path.with_name('preparation_summary.json').read_text())['lab_dir'])/'isp-capture.pcap'
 if not source.exists():raise FileNotFoundError(source)
 identity=file_identity(source);reader=PcapReader(source)
 states={};sessions=Counter();records={};last_progress=time.monotonic()
 for p in timestamp_order(reader.packets(),reader.counts):
  key=(p.protocol,*sorted((p.src,p.dst)))
  f=states.get(key)
  if f is None or (p.protocol=='TCP' and p.flags&2 and p.src in f.syns and p.sequence not in f.syns[p.src]):
   f=Flow(key,sessions[key],p.timestamp,p.timestamp);sessions[key]+=1;states[key]=f
   records[f.flow_id]={'start':p.timestamp,'end':p.timestamp,'direction':-1,'runs':0,'returns':[]}
  record=records[f.flow_id];record['end']=p.timestamp
  if p.flags&2:f.syns.setdefault(p.src,set()).add(p.sequence)
  size=p.payload_size;direction=int(p.src!=key[1])
  if p.protocol=='TCP' and size:
   highest=f.highwater.get(direction,p.sequence)
   size=max(0,p.sequence+size-max(p.sequence,highest))
   f.highwater[direction]=max(highest,p.sequence+p.payload_size)
  if size and direction!=record['direction']:
   record['direction']=direction;record['runs']+=1
   if record['runs']%2==0 and len(record['returns'])<100:record['returns'].append(p.timestamp)
  if time.monotonic()-last_progress>30:
   print('[scan]',run,reader.counts['records'],'records',flush=True);last_progress=time.monotonic()
 assert identity==file_identity(source)
 with new_directory(target) as dest:
  with gzip.open(dest/'flows.json.gz','wt') as stream:json.dump(records,stream)
  write_json(dest/'source.json',identity)
 print('[scan done]',run,len(records),'flows',flush=True)


def infer(path,arch,device):
 run=path.parent.name;target=OUT/'scores'/arch/run
 if target.exists():return
 frame=load_datasets([path]);model=Predictor(ROOT/'models'/f'online-causal-20261125-{arch}',device if arch=='cnn' else 'cpu',2)
 assert run in model.metadata['test_runs'] and run not in model.metadata['training_runs']
 features=feature_frame(frame).loc[:,list(COLUMNS)]
 if arch=='cnn':
  import torch
  normalized=model.normalize(features.to_numpy(dtype=np.float32))
  normalized=np.vstack([normalized,np.zeros((1,len(COLUMNS)),dtype=np.float32)])
  neighbors=trailing_indices(frame)
 parts=[]
 for offset in range(0,len(frame),1024):
  if arch=='xgboost':p=model.model.predict_proba(features.iloc[offset:offset+1024])
  else:
   with torch.inference_mode():
    x=torch.from_numpy(normalized[neighbors[offset:offset+1024]]).to(device)
    p=model.model(x).softmax(dim=1).cpu().numpy()
  parts.append(1-p[:,model.classes.index('other')])
 with new_directory(target) as dest:
  result=frame[['run_id','flow_id','bucket_index','timestamp','seconds_from_flow_start','bytes_total','packets_total','label_transport','noise_family']].copy()
  result['score_v2']=np.concatenate(parts)
  result.to_csv(dest/'scores.csv',index=False)
 print('[scores]',arch,run,len(frame),flush=True)


def flow_arrays(arch):
 items=[];unmatched=0
 for path in PATHS:
  run=path.parent.name
  frame=pd.read_csv(OUT/'scores'/arch/run/'scores.csv')
  with gzip.open(OUT/'turns'/run/'flows.json.gz','rt') as stream:records=json.load(stream)
  frame=frame.sort_values(['flow_id','bucket_index'],kind='stable')
  ids=frame.flow_id.astype(str).to_numpy()
  starts=np.r_[0,np.flatnonzero(ids[1:]!=ids[:-1])+1,len(frame)]
  transport=frame.label_transport.to_numpy();family=frame.noise_family.to_numpy()
  timestamps=frame.timestamp.to_numpy();age=frame.seconds_from_flow_start.to_numpy()
  score=frame.score_v2.to_numpy();volume=frame.bytes_total.to_numpy();packets=frame.packets_total.to_numpy()
  for left,right in zip(starts[:-1],starts[1:]):
   labels=set(transport[left:right])
   if labels=={'bitcoin_v2'}:positive=True
   elif labels.issubset({'other','bitcoin_v1'}):positive=False
   else:continue
   flow=ids[left];record=records.get(flow)
   if record is None:unmatched+=1;continue
   length=right-left
   items.append({'run':run,'positive':positive,'legacy_v1':labels=={'bitcoin_v1'},'flow':flow,'family':str(family[left]),
     'scores':np.cumsum(score[left:right])/np.arange(1,length+1),
     'age':age[left:right]+1.5,
     'turns':np.searchsorted(record['returns'],timestamps[left:right]+.25,side='right'),
     'windows':np.arange(1,length+1),
     'bytes':np.cumsum(volume[left:right]),'packets':np.cumsum(packets[left:right])})
 if unmatched:raise ValueError(f'{unmatched} labeled flows have no raw-PCAP match; no silent exclusion allowed')
 return items


def measure(items,threshold,n,k,deadline=None):
 deadline=PLAN['deadline_seconds'] if deadline is None else deadline
 tp=fp=tn=fn=positive_eligible=negative_eligible=fp_v1=negative_v1=0;ages=[];wins=[];turns=[];sizes=[]
 families=Counter()
 for f in items:
  eligible=(f['age']<=deadline)&(f['windows']>=n)&(f['turns']>=k)
  if np.any(eligible):
   positive_eligible+=f['positive'];negative_eligible+=not f['positive']
  mask=eligible&(f['scores']>=threshold)
  passing=np.flatnonzero(mask);blocked=len(passing)>0
  tp+=bool(blocked and f['positive']);fp+=bool(blocked and not f['positive'])
  fn+=bool(not blocked and f['positive']);tn+=bool(not blocked and not f['positive'])
  negative_v1+=bool(not f['positive'] and f.get('legacy_v1',False))
  fp_v1+=bool(blocked and not f['positive'] and f.get('legacy_v1',False))
  if blocked and not f['positive']:families[f.get('family','unknown')]+=1
  if blocked and f['positive']:
   i=passing[0];ages.append(float(f['age'][i]));wins.append(int(f['windows'][i]));turns.append(int(f['turns'][i]));sizes.append(float(f['bytes'][i]))
 return {'threshold':threshold,'min_windows':n,'min_roundtrips':k,'deadline_seconds':deadline,'tp':tp,'fp':fp,'tn':tn,'fn':fn,
  'bitcoin_evidence_eligible':positive_eligible,'background_evidence_eligible':negative_eligible,
  'legacy_v1_negative_flows':negative_v1,'legacy_v1_blocked':fp_v1,'background_blocked':fp-fp_v1,
  'background_negative_flows':fp+tn-negative_v1,
  'false_blocked_families':dict(families),
  'recall':tp/(tp+fn),'fpr':fp/(fp+tn),'precision':tp/(tp+fp) if tp+fp else 0.,
  'median_seconds':float(np.median(ages)) if ages else None,'p95_seconds':float(np.quantile(ages,.95)) if ages else None,
  'max_seconds':float(np.max(ages)) if ages else None,
  'median_windows':float(np.median(wins)) if wins else None,'median_roundtrips':float(np.median(turns)) if turns else None,
  'median_payload_bytes_used':float(np.median(sizes)) if sizes else None}


def evaluate(arch):
 target=OUT/'policies'/arch
 if target.exists():return
 items=flow_arrays(arch);cal=[f for f in items if f['run'] in CALIBRATION];test=[f for f in items if f['run'] not in CALIBRATION]
 grid=[measure(cal,t,n,k) for t in PLAN['thresholds'] for n in PLAN['minimum_windows'] for k in PLAN['minimum_roundtrips']]
 feasible=[r for r in grid if r['fpr']<=PLAN['target_fpr']]
 selected=max(feasible,key=lambda r:(r['recall'],-(r['median_seconds'] or 1e9),r['threshold'],r['min_windows'],r['min_roundtrips'])) if feasible else None
 snapshots=[]
 for k in PLAN['snapshots']:
  for t in [.5,.9,.99]:
   reached=pos=neg=tp=fp=0;ages=[];actual=[]
   for f in test:
    eligible=np.flatnonzero((f['turns']>=k)&(f['age']<=60))
    if not len(eligible):continue
    i=eligible[0];reached+=1;pos+=f['positive'];neg+=not f['positive']
    pred=f['scores'][i]>=t;tp+=bool(pred and f['positive']);fp+=bool(pred and not f['positive'])
    ages.append(f['age'][i]);actual.append(f['turns'][i])
   snapshots.append({'required_roundtrips':k,'threshold':t,'reached_flows':reached,'bitcoin_reached':pos,'background_reached':neg,
    'tp':tp,'fp':fp,'recall_among_reached':tp/pos if pos else None,'fpr_among_reached':fp/neg if neg else None,
    'median_seconds':float(np.median(ages)) if ages else None,'median_actual_roundtrips':float(np.median(actual)) if actual else None})
 with new_directory(target) as dest:
  pd.DataFrame(grid).to_csv(dest/'calibration_grid.csv',index=False)
  pd.DataFrame(snapshots).to_csv(dest/'exchange_snapshots.csv',index=False)
  result={'architecture':arch,'calibration_flows':len(cal),'evaluation_flows':len(test),'selected_on_calibration':selected,
    'evaluation':measure(test,selected['threshold'],selected['min_windows'],selected['min_roundtrips']) if selected else None,
    'targets_met_on_evaluation':False,'policy':'block on first qualifying prefix; otherwise leave unblocked; no window after 60 s used',
    'score_definition':'running mean of 1-P(other); model scores, not calibrated probabilities or independent evidence',
    'roundtrips':'payload direction-run pairs, not message or RPC boundaries; stages quantized by 250ms windows',
    'scope':'observed connection starts; TCP SYN is not required; legacy v1 counts as non-v2'}
  if result['evaluation']:
   v=result['evaluation'];result['targets_met_on_evaluation']=v['recall']>=.95 and v['fpr']<=.001
   result['evaluation_time_curve']=[measure(test,selected['threshold'],selected['min_windows'],selected['min_roundtrips'],deadline=t) for t in [5,10,30,60,120,300]]
  write_json(dest/'summary.json',result)
 print('[policy]',json.dumps(result),flush=True)


def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--device',choices=['cpu','cuda'],default='cpu');args=parser.parse_args()
 plan=HERE/'plan.json'
 if plan.exists():assert json.loads(plan.read_text())==PLAN
 else:write_json(plan,PLAN)
 for p in PATHS:scan(p)
 for arch in ['xgboost','cnn']:
  for p in PATHS:infer(p,arch,args.device)
  evaluate(arch)


if __name__=='__main__':main()
