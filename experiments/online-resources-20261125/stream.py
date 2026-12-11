"""Packet iterator -> flow state -> closed causal windows, with no full-flow buffering."""
from collections import Counter, deque
from dataclasses import dataclass, field
import heapq
import itertools
import math

import numpy as np

from causal import COLUMNS
from bip324_traffic_ml.capture.extract import Flow, phase


@dataclass
class State:
    flow: Flow
    token: int
    previous: list = field(default_factory=lambda:[None,None])
    recent: deque = field(default_factory=lambda:deque(maxlen=4))
    context: deque = field(default_factory=lambda:deque(maxlen=9))
    scheduled: set = field(default_factory=set)


class WindowStream:
    def __init__(self, idle_seconds=3600):
        self.active={}
        self.sessions=Counter()
        self.timers=[]
        self.expiries=[]
        self.serial=itertools.count()
        self.idle_seconds=idle_seconds
        self.stats=Counter()

    def due(self, watermark):
        while self.timers and self.timers[0][0]<=watermark:
            ready,token,key,index=heapq.heappop(self.timers)
            state=self.active.get(key)
            if state is None or state.token!=token:
                continue
            state.scheduled.discard(index)
            yield self.row(state,index,ready)
        while self.expiries and self.expiries[0][0]<=watermark:
            _,token,key=heapq.heappop(self.expiries)
            state=self.active.get(key)
            if state is None or state.token!=token:
                continue
            expiry=state.flow.end+self.idle_seconds
            if expiry<=watermark and not state.scheduled:
                del self.active[key]
                self.stats['expired_flows']+=1
            else:
                heapq.heappush(self.expiries,(max(expiry,watermark+.25),token,key))

    def add(self,packet):
        key=(packet.protocol,*sorted((packet.src,packet.dst)))
        state=self.active.get(key)
        reset=(state is not None and packet.protocol=='TCP' and packet.flags&2
               and packet.src in state.flow.syns and packet.sequence not in state.flow.syns[packet.src])
        if reset:
            for index in sorted(state.scheduled):
                yield self.row(state,index,packet.timestamp)
            del self.active[key]
            state=None
        if state is None:
            f=Flow(key,self.sessions[key],packet.timestamp,packet.timestamp)
            self.sessions[key]+=1
            state=State(f,next(self.serial))
            self.active[key]=state
            heapq.heappush(self.expiries,(packet.timestamp+self.idle_seconds,state.token,key))
            self.stats['flows_started']+=1
        flow=state.flow
        flow.add(packet,.25)
        if packet.payload_size:
            index=int((packet.timestamp-flow.start)/.25)
            if (index,0) in flow.buckets or (index,1) in flow.buckets:
                if index not in state.scheduled:
                    state.scheduled.add(index)
                    heapq.heappush(self.timers,(flow.start+(index+1)*.25,state.token,key,index))
        self.stats['packets']+=1
        self.stats['payload_bytes_on_wire']+=packet.payload_size
        self.stats['peak_active_flows']=max(self.stats['peak_active_flows'],len(self.active))
        self.stats['peak_window_timers']=max(self.stats['peak_window_timers'],len(self.timers))

    def row(self,state,index,ready):
        f=state.flow
        row={c:0. for c in COLUMNS}
        first=None
        for direction,name in enumerate(('a_to_b','b_to_a')):
            bucket=f.buckets.pop((index,direction),None)
            if bucket is None:continue
            duration=bucket.last-bucket.first
            row[f'observed_bytes_{name}']=bucket.size
            row[f'packet_count_{name}']=bucket.count
            row[f'burst_duration_seconds_{name}']=duration
            row[f'burst_density_bytes_per_second_{name}']=bucket.size/max(duration,.25)
            previous=state.previous[direction]
            row[f'previous_bucket_gap_seconds_{name}']=max(0.,bucket.first-(bucket.first if previous is None else previous))
            state.previous[direction]=bucket.last
            first=bucket.first if first is None else min(first,bucket.first)
        row['bytes_total']=row['observed_bytes_a_to_b']+row['observed_bytes_b_to_a']
        row['packets_total']=row['packet_count_a_to_b']+row['packet_count_b_to_a']
        row['byte_direction_ratio']=abs(row['observed_bytes_a_to_b']-row['observed_bytes_b_to_a'])/max(row['bytes_total'],1)
        row['seconds_from_flow_start']=f.start+index*.25-f.start
        row['observed_is_tcp']=int(f.key[0]=='TCP')
        row['phase_'+phase(first-f.start)]=1.
        for lag in (1,2,4):
            row[f'bytes_total_lag_{lag}']=state.recent[-lag][0] if len(state.recent)>=lag else 0.
        row['bytes_previous_4_buckets']=sum(x[0] for x in state.recent)
        row['packets_previous_4_buckets']=sum(x[1] for x in state.recent)
        state.recent.append((row['bytes_total'],row['packets_total']))
        self.stats['windows']+=1
        return {'flow_id':f.flow_id,'bucket_index':index,'timestamp':f.start+index*.25,
                'ready_at':ready,'values':np.array([row[c] for c in COLUMNS],dtype=np.float32),
                'state':state}
