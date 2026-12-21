import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from human_motion import client, measure, controls
from series_report import compare, simulated


class MotionTest(unittest.TestCase):
    def test_equal_sampling(self):
        ticks = np.arange(128)
        data = np.zeros((128,9))
        data[:,0] = ticks
        data[:,1] = 2
        data[:,2] = ticks*2
        data[:,5] = (179+ticks/10+180)%360-180
        data[:,7] = 512
        with TemporaryDirectory() as temp:
            path = Path(temp)/'motion.csv'
            np.savetxt(path,data,delimiter=',')
            r = client(path)
            self.assertEqual(len(r['net']),3)
            np.testing.assert_allclose(r['net'],3.2,atol=.0001)
            np.testing.assert_array_equal(r['distance'],64)
            np.testing.assert_array_equal(r['lateral'],1)
            # Missing intervening native tick. No segment may bridge the gap.
            np.savetxt(path,np.delete(data,9,axis=0),delimiter=',')
            self.assertEqual(len(client(path)['net']),2)
            data[10:,1] = 3
            np.savetxt(path,data,delimiter=',')
            self.assertEqual(len(client(path)['net']),2)

    def test_resets(self):
        p = np.zeros((25,1,5))
        p[7:,:,0] = 200
        ok = np.ones((24,1),bool)
        ok[20] = False
        r = measure(p,controls(np.zeros((24,1),int)),ok)
        self.assertEqual(r['t'].tolist(),[15])

    def test_paired(self):
        base = dict(worlds=24,seconds=30,profile='both',kills=[1]*24,deaths=[2]*24,damage=[90]*24)
        rows = [dict(base,seed=n) for n in range(4)]
        data = simulated(dict(results=rows))
        self.assertEqual(compare(data,data)['paired_kd_delta_ci95'],[0.,0.])
        with self.assertRaises(ValueError):
            simulated(dict(results=rows+rows))
