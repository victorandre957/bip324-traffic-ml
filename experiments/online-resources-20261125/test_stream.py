import unittest
import numpy as np
import pandas as pd

from causal import COLUMNS, trailing_indices, trailing_context
from stream import WindowStream
from bip324_traffic_ml.capture.pcap import Packet
from bip324_traffic_ml.capture.extract import Flow
from bip324_traffic_ml.features import build_windows,feature_frame


class CausalityTests(unittest.TestCase):
    def test_replay_timer_predicts_before_next_packet_arrives(self):
        from collections import Counter
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        import replay
        class Clock:
            value=100.
            def now(self):return self.value
            def sleep(self,seconds):self.value+=seconds
        clock=Clock()
        a,b=('10.0.0.1',123),('10.0.0.2',456)
        packets=[Packet(0.,'TCP',a,b,0,b'',1,2),
                 Packet(.01,'TCP',a,b,30,b'a',2,16),
                 Packet(5.,'TCP',b,a,0,b'',1,16)]
        class Reader:
            counts=Counter(records=3)
            def packets(self):return iter(packets)
        class Predictor:
            architecture='xgboost'
            calls=[]
            def predict(self,values,contexts):
                self.calls.append(clock.now())
                return np.zeros(len(values),dtype=int)
        predictor=Predictor()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'capture.pcap';path.write_bytes(b'')
            with patch.object(replay,'PcapReader',return_value=Reader()), \
                 patch.object(replay.time,'perf_counter',clock.now), \
                 patch.object(replay.time,'sleep',clock.sleep):
                result=replay.run_file({'pcap':str(path),'dataset':'fixture'},predictor,paced_seconds=6)
        self.assertEqual(predictor.calls,[101.5])
        self.assertAlmostEqual(result['decision_latency_from_window_end_seconds']['1.0'],1.25)

    def test_stream_matches_offline_causal_columns(self):
        a,b=('10.0.0.1',123),('10.0.0.2',456)
        packets=[Packet(0.,'TCP',a,b,0,b'',100,2),
                 Packet(.01,'TCP',a,b,30,b'a',101,16),
                 Packet(.02,'TCP',b,a,20,b'b',500,16),
                 Packet(.05,'TCP',a,b,30,b'a',101,16), # retransmission
                 Packet(.27,'TCP',a,b,50,b'c',131,16),
                 Packet(1.1,'TCP',b,a,15,b'd',520,16),
                 Packet(5.1,'TCP',a,b,70,b'e',181,16)]
        flow=Flow(('TCP',a,b),0,0.,0.)
        stream=WindowStream();rows=[]
        for p in packets:
            rows.extend(stream.due(p.timestamp));rows.extend(stream.add(p));flow.add(p,.25)
        rows.extend(stream.due(float('inf')))
        old=build_windows('test',pd.DataFrame(flow.timeline('test',.25)),pd.DataFrame([flow.feature_row('test')]))
        expected=feature_frame(old).loc[:,list(COLUMNS)].to_numpy(dtype=np.float32)
        actual=np.stack([r['values'] for r in rows])
        np.testing.assert_allclose(actual,expected,rtol=2e-5,atol=1e-4)

    def test_closed_window_is_unchanged_by_future_payload(self):
        a,b=('10.0.0.1',123),('10.0.0.2',456)
        stream=WindowStream()
        list(stream.add(Packet(0.,'TCP',a,b,30,b'a',1,16)))
        row=list(stream.due(.25))[0]
        saved=row['values'].copy()
        list(stream.add(Packet(10.,'TCP',b,a,100000,b'b',1,16)))
        list(stream.due(10.25))
        np.testing.assert_array_equal(row['values'],saved)
        self.assertEqual(saved[COLUMNS.index('bytes_total')],30)

    def test_cnn_neighbors_are_current_or_past_and_do_not_cross_flow(self):
        frame=pd.DataFrame({'run_id':['r']*5,'flow_id':['a']*4+['b'],
                            'bucket_index':[0,1,3,4,0]})
        neighbors=trailing_indices(frame)
        self.assertEqual(neighbors.shape,(5,9))
        for i in range(len(frame)):
            self.assertEqual(neighbors[i,-1],i)
            self.assertTrue(all(j<=i for j in neighbors[i] if j<len(frame)))
        self.assertEqual(neighbors[4,:-1].tolist(),[len(frame)]*8)

    def test_live_context_matches_training_mask_across_missing_buckets(self):
        from collections import deque
        frame=pd.DataFrame({'run_id':['r']*5,'flow_id':['a']*5,'bucket_index':[0,2,3,6,7]})
        values=np.repeat(np.arange(1,6,dtype=np.float32)[:,None],len(COLUMNS),axis=1)
        padded=np.vstack([values,np.zeros((1,len(COLUMNS)),dtype=np.float32)])
        expected=padded[trailing_indices(frame)]
        history=deque(maxlen=9)
        for i,bucket in enumerate(frame.bucket_index):
            history.append((bucket,values[i]))
            np.testing.assert_array_equal(trailing_context(history,bucket),expected[i])


if __name__=='__main__':unittest.main()
