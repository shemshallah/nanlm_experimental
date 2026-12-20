import unittest
import numpy as np
from binarylm.coalition_predictive_discovery import coalition_discovery

class CoalitionDiscoveryTests(unittest.TestCase):
    def built(self,P,bits):
        P=np.asarray(P,dtype=float); bits=np.asarray(bits,dtype=float)
        return {"masked_P":P.tolist(),"masked_bits":bits.tolist(),
                "masked_events":len(bits),"T":len(bits),
                "expert_names":["incumbent"]+[f"w{i}" for i in range(1,P.shape[0])]}
    def test_empty_coalition_zero_gain(self):
        r=coalition_discovery(self.built([[.7,.3],[.8,.2]],[1,0]))
        self.assertAlmostEqual(r["coalition_gain_bpb_on_masked"]["0"],0.0)
    def test_shapley_efficiency(self):
        rng=np.random.default_rng(7)
        r=coalition_discovery(self.built(rng.uniform(.1,.9,(4,100)),rng.integers(0,2,100)))
        self.assertAlmostEqual(sum(r["shapley_gain_bpb_on_masked"].values()),
                               r["full_coalition_gain_bpb_on_masked"],places=10)
    def test_mobius_reconstructs_full_coalition(self):
        rng=np.random.default_rng(17)
        r=coalition_discovery(self.built(rng.uniform(.1,.9,(4,127)),rng.integers(0,2,127)))
        terms=r["mobius_interaction_gain_bpb_on_masked"]
        self.assertAlmostEqual(sum(terms.values()),r["full_coalition_gain_bpb_on_masked"],places=10)
        self.assertIn("7",terms)  # genuine three-way interaction
    def test_window_partition_and_summary(self):
        r=coalition_discovery(self.built(np.full((3,9),.6),np.ones(9)),window_events=4)
        self.assertEqual([x["events"] for x in r["window_results"]],[4,4,1])
        self.assertEqual(r["window_summary"]["count"],3)
    def test_shuffle_null_reproducible(self):
        rng=np.random.default_rng(23)
        b=self.built(rng.uniform(.1,.9,(4,200)),rng.integers(0,2,200))
        a=coalition_discovery(b,shuffle_replicates=32,shuffle_seed=4)
        c=coalition_discovery(b,shuffle_replicates=32,shuffle_seed=4)
        self.assertEqual(a["full_synergy_shuffle_null"],c["full_synergy_shuffle_null"])
    def test_empty_stream(self):
        r=coalition_discovery(self.built(np.empty((4,0)),np.empty(0)))
        self.assertEqual(r["masked_events"],0)
        self.assertEqual(r["window_summary"]["count"],0)

if __name__=="__main__": unittest.main()
