import unittest
import numpy as np
from run import measure


def flow(positive,scores,ages=None,turns=None):
 n=len(scores)
 return {'positive':positive,'scores':np.array(scores),'age':np.array(ages or [1.5+i*.25 for i in range(n)]),
         'turns':np.array(turns or [0]*n),'windows':np.arange(1,n+1),'bytes':np.arange(1,n+1)*100}


class PolicyTests(unittest.TestCase):
 def test_first_hit_is_not_reversed_by_later_evidence(self):
  positive=flow(True,[.95,.4]);noise=flow(False,[.95,.1])
  result=measure([positive,noise],.9,1,0)
  self.assertEqual((result['tp'],result['fp']),(1,1))
  self.assertEqual(result['median_seconds'],1.5)
 def test_requires_observed_windows_and_direction_returns(self):
  positive=flow(True,[.99,.99,.99],turns=[0,1,2]);noise=flow(False,[.1,.1,.1])
  result=measure([positive,noise],.9,2,1)
  self.assertEqual(result['tp'],1)
  self.assertEqual(result['median_seconds'],1.75)
 def test_missing_evidence_is_not_dropped_from_denominator(self):
  result=measure([flow(True,[.99]),flow(False,[.1])],.9,3,1)
  self.assertEqual((result['fn'],result['tn']),(1,1))
  self.assertEqual(result['bitcoin_evidence_eligible'],0)
 def test_future_after_deadline_cannot_trigger_block(self):
  result=measure([flow(True,[.1,.99],ages=[1.5,61]),flow(False,[.1])],.9,1,0)
  self.assertEqual(result['tp'],0)
  self.assertEqual(result['fn'],1)


if __name__=='__main__':unittest.main()
