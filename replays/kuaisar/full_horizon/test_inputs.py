"""Check label maturity against an independent small-event oracle."""
import sys
from pathlib import Path
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'post-rejection/20261104'))
from prepare_kuaisar_transfer import row_features
from prepare_kuaisar import unambiguous_anchors


class EndpointTests(unittest.TestCase):
    def test_deadlines_and_pending_slots(self):
        times=np.array([0,10000,20000,1800000,1820000],dtype=np.int64)
        searches=np.array([35000,1820000,1840000],dtype=np.int64)
        t,y,r,x,official,strict=row_features(times,searches,4000000)
        expected=[];resolved=[]
        for at in times:
            future=[v for v in searches if at<v<=at+1800000]
            expected.append(bool(future));resolved.append(min(future) if future else at+1800000)
        np.testing.assert_array_equal(y,expected);np.testing.assert_array_equal(r,resolved)
        for i,now in enumerate(t):
            for slot in range(10):
                prior=i-slot-1
                if prior<0:
                    self.assertTrue(np.isnan(official[i,slot]));self.assertTrue(np.isnan(strict[i,slot]))
                else:
                    self.assertEqual(official[i,slot],expected[prior])
                    self.assertEqual(strict[i,slot],expected[prior] if resolved[prior]<=now else -1)
                    self.assertEqual(x[i,10+slot],resolved[prior]<=now)

    def test_recorded_followup_boundary(self):
        t=np.array([0,1800000,1800001],dtype=np.int64)
        out=row_features(t,np.empty(0,dtype=np.int64),3600000)
        np.testing.assert_array_equal(out[0],[0,1800000]);np.testing.assert_array_equal(out[2],[1800000,3600000])

    def test_future_search_changes_only_unavailable_label(self):
        t=np.array([0,10000,20000],dtype=np.int64)
        a=row_features(t,np.array([35000],dtype=np.int64),4000000)
        b=row_features(t,np.empty(0,dtype=np.int64),4000000)
        np.testing.assert_array_equal(a[3],b[3]);np.testing.assert_array_equal(a[5],b[5])
        self.assertFalse(np.array_equal(a[4],b[4],equal_nan=True))

    def test_equal_timestamp_search_cannot_enter_prediction_population(self):
        t=np.array([0,10000,20000]);s=np.array([10000])
        np.testing.assert_array_equal(unambiguous_anchors(t,s),[True,False,True])


if __name__=='__main__':unittest.main()
