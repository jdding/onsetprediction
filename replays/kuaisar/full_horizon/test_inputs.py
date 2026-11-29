"""Check label maturity against an independent small-event oracle."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np

from prepare_kuaisar import row_features, unambiguous_anchors


class EndpointTests(unittest.TestCase):
    def test_prepare_cli_writes_inputs_and_receipt(self):
        entry = Path(__file__).with_name("prepare_kuaisar.py").resolve()
        base = 1_700_000_000_000
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, column, offsets in [
                ("rec_inter.csv", "timestamp", [0, 10_000, 20_000, 3_600_000]),
                ("src_inter.csv", "search_session_timestamp", [10_000, 35_000, 3_600_000]),
            ]:
                with (root / name).open("w", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow(["user_id", column])
                    writer.writerows((user, base + offset) for user in (1, 32) for offset in offsets)

            output = root / "prepared"
            subprocess.run([sys.executable, str(entry), "--raw", str(root), "--out", str(output)],
                           cwd=root, check=True, stdout=subprocess.DEVNULL)
            receipt = json.loads((output / "INPUTS.json").read_text())
            inputs = output / "inputs.npz"
            self.assertEqual(receipt["input_sha256"], hashlib.sha256(inputs.read_bytes()).hexdigest())
            self.assertEqual(receipt["source_sha256"], hashlib.sha256(entry.read_bytes()).hexdigest())
            with np.load(inputs, allow_pickle=False) as arrays:
                self.assertEqual(receipt["total_anchors"], 6)
                np.testing.assert_array_equal(arrays["eligible"], arrays["time"] != base + 10_000)
                self.assertEqual(arrays["timing"].shape, (6, 27))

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
