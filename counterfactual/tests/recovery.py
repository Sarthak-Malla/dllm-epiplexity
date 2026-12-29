"""CPU fixtures: python -m counterfactual.tests.recovery."""
import unittest

from ..analysis.recovery import divergence, overlap, score, early, EOS


class Recovery(unittest.TestCase):
    def test_suffix(self):
        a = [1]*16+[2,EOS,3]
        self.assertFalse(divergence(a,a[:-1]+[4],0)["changed"])
        d = divergence(a,[1]*16+[EOS],0)
        self.assertTrue(d["later"] and not d["later_common"])
        self.assertEqual(d["slots"],1)
        self.assertTrue(divergence(a,[1]*16+[5],0)["later_common"])

    def test_union(self):
        r = dict(base_grade=0,doc=1,trials=[dict(grades=dict(delay=1,swap=0,random=0)),
                                           dict(grades=dict(delay=0,swap=1,random=0))])
        d = overlap([r],0)
        self.assertEqual(d["docs"],{"delay+swap":[1]})
        self.assertEqual(d["states"],{"delay":1,"swap":1})

    def test_cutoff(self):
        m = dict(confidence=[.2],margin=[.1],entropy=[.9],flips=[0])
        frames = [dict(a=m,b=m,kind="D0",jsd=[0])]*8
        self.assertEqual(early(frames),early(frames+[{}]))
        r = dict(index=0,base_grade=0,frames=frames,
                 trials=[dict(step=i,grades={"delay":int(i!=8)}) for i in (7,8,9)])
        self.assertEqual(score([r],True)["positive"],0)
        self.assertEqual(score([r],False)["positive"],1)


if __name__ == "__main__":
    unittest.main()
