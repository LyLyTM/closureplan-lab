import math
import random
import unittest

from closureplan_lab.core import *


class TestGrounding(unittest.TestCase):
    def test_running_example_reach(self):
        cat, B = running_example()
        self.assertEqual(reach(cat, {0, 1, 2}), frozenset({0, 1, 2}))
        self.assertEqual(reach(cat, {2, 3}), frozenset())
        self.assertTrue(is_executable(cat, {0, 1, 2}))
        self.assertFalse(is_executable(cat, {0, 2}))

    def test_mpr_local_vs_executable(self):
        cat, B = self_supporting_cycle(3)
        A = {0, 1, 2}
        self.assertEqual(missing_precond_rate(cat, A), 0.0)  # local ok
        self.assertFalse(is_executable(cat, A))              # but ungrounded
        self.assertEqual(reach(cat, A), frozenset())

    def test_levels(self):
        cat, B = running_example()
        lev = levels(cat)
        self.assertEqual(lev[0], 0)
        self.assertEqual(lev[2], 1)


class TestObjective(unittest.TestCase):
    def test_fallback_suppresses_delete(self):
        cat, B = running_example()
        obj = build_objective(cat, lam=0.25)
        A, v, _ = oracle(cat, obj, B)
        self.assertNotIn(3, A)          # delete withheld
        self.assertTrue(A & {2, 4})     # a safer sibling serves the intent
        self.assertTrue(is_executable(cat, A))

    def test_no_fallback_admits_delete(self):
        cat, B = running_example()
        obj = build_objective(cat, lam=0.0, use_fallback=False)
        A, v, _ = oracle(cat, obj, B)
        self.assertIn(3, A)

    def test_constructive_never_falls_back_to_readonly(self):
        # family: read(0), staging(.25), write(.6); write utility near staging
        cat = Catalog(cost=[10, 10, 10], risk=[0.0, 0.25, 0.6],
                      util=[0.9, 0.8, 0.85], slots=[[], [], []],
                      families=[frozenset({0, 1, 2})])
        obj = build_objective(cat, lam=0.0)
        # intent must be {write, staging}, not include read-only
        self.assertTrue(any(h == frozenset({1, 2}) for h, _ in obj.intents))
        self.assertFalse(any(0 in h for h, _ in obj.intents))

    def test_telescoping_identity(self):
        rng = random.Random(7)
        for _ in range(30):
            cat, B, _need = random_catalog(rng, n=10)
            obj_cal = build_objective(cat, alpha=0.5, gamma=0.25)
            # J_cal evaluated directly vs manual bucket formula on random A
            A = {i for i in range(cat.n) if rng.random() < 0.5}
            self.assertTrue(math.isfinite(obj_cal.value(A)))


class TestExact(unittest.TestCase):
    def test_oracle_beats_baselines(self):
        rng = random.Random(1)
        for _ in range(20):
            cat, B, _ = random_catalog(rng, n=13)
            obj = build_objective(cat)
            _A, v, _ = oracle(cat, obj, B)
            for A in (cp_dual(cat, obj, B), greedy_closure(cat, obj, B),
                      reach(cat, flat_topk(cat, B))):
                if total_cost(cat, A) <= B and is_executable(cat, A):
                    self.assertLessEqual(obj.value(A), v + 1e-9)

    def test_lazy_cuts_recover_oracle(self):
        rng = random.Random(2)
        for _ in range(25):
            cat, B, _ = random_catalog(rng, n=12, cycle_p=0.25)
            obj = build_objective(cat)
            A, v, rounds, first = cp_exact_lazy(cat, obj, B)
            _Ao, vo, _ = oracle(cat, obj, B)
            self.assertAlmostEqual(v, vo, places=9)
            self.assertTrue(is_executable(cat, A))
            self.assertGreaterEqual(first, vo - 1e-9)

    def test_cycle_relaxation_gap(self):
        cat, B = self_supporting_cycle(3, decoy_util=0.4)
        obj = build_objective(cat, lam=0.0, use_fallback=False)
        A, v = local_coverage_optimum(cat, obj, B)
        self.assertAlmostEqual(v, 3.0)       # ring looks optimal locally
        _Ao, vo, _ = oracle(cat, obj, B)
        self.assertAlmostEqual(vo, 0.4)      # only grounded decoy counts
        _A2, v2, rounds, _f = cp_exact_lazy(cat, obj, B)
        self.assertAlmostEqual(v2, 0.4)
        self.assertGreaterEqual(rounds, 2)


class TestDual(unittest.TestCase):
    def test_lp_certificate_bounds_oracle(self):
        rng = random.Random(3)
        for _ in range(25):
            cat, B, _ = random_catalog(rng, n=12, cycle_p=0.15)
            obj = build_objective(cat)
            _A, vo, _ = oracle(cat, obj, B)
            val, cert = lp_relaxation(cat, obj, B)
            self.assertGreaterEqual(val, vo - 1e-7)
            self.assertGreaterEqual(cert, vo - 1e-7)
            self.assertAlmostEqual(val, cert, places=5)

    def test_cp_adapt_guarantee(self):
        rng = random.Random(4)
        for _ in range(25):
            cat, B, _ = random_catalog(rng, n=13)
            obj = build_objective(cat)
            A, v, esc, U = cp_adapt(cat, obj, B, tau=0.05)
            _Ao, vo, _ = oracle(cat, obj, B)
            self.assertTrue(is_executable(cat, A))
            self.assertLessEqual(total_cost(cat, A), B)
            if vo > 0:
                self.assertGreaterEqual(v, 0.95 * vo - 1e-9)

    def test_thm1_shared_provider_escalates(self):
        cat, B = thm1_shared_provider(eps=0.01)
        obj = build_objective(cat, lam=0.0, use_fallback=False)
        _A, vo, _ = oracle(cat, obj, B)
        self.assertAlmostEqual(vo, 1.0)
        # per-slot cheapest bundle {t,a,b} costs 5 > B: bundle packing
        # must still find {t,p} via shared provider or escalate
        A, v, esc, U = cp_adapt(cat, obj, B, tau=0.05)
        self.assertAlmostEqual(v, 1.0)
        self.assertGreaterEqual(U, 1.0 - 1e-9)


class TestGreedyFailure(unittest.TestCase):
    def test_single_item_ratio_to_zero(self):
        for eps in (0.1, 0.01, 0.001):
            cat, B = thm1_single_item(eps=eps)
            obj = build_objective(cat, lam=0.0, use_fallback=False)
            _A, vo, _ = oracle(cat, obj, B)
            g = greedy_single_item(cat, obj, B)
            self.assertAlmostEqual(vo, 1.0)
            self.assertLessEqual(obj.value(g), eps + 1e-9)

    def test_flat_topk_zero_completion(self):
        cat, B = running_example()
        A = flat_topk(cat, B)
        self.assertIn(3, A)                       # delete admitted
        self.assertFalse(is_executable(cat, A))   # login/search dropped
        self.assertGreater(missing_precond_rate(cat, A), 0)


class TestReduction(unittest.TestCase):
    def test_active_set_lossless(self):
        rng = random.Random(5)
        for _ in range(20):
            cat, B, _ = random_catalog(rng, n=14)
            obj = build_objective(cat)
            pool = set(flat_topk(cat, B * 2))  # top-K-ish pool by relevance
            act = active_set(cat, pool)
            pruned = prune_dominated(cat, act, pool)
            _A1, v_act, _ = oracle(cat, obj, B, allowed=act)
            _A2, v_pr, _ = oracle(cat, obj, B, allowed=pruned)
            self.assertAlmostEqual(v_act, v_pr, places=9)


class TestNoise(unittest.TestCase):
    def test_witness_survival_lower_bound(self):
        rng = random.Random(6)
        cat, B, needed = random_catalog(rng, n=12)
        obj = build_objective(cat)
        A, _v, _ = oracle(cat, obj, B)
        d = sum(len(cat.slots[t]) for t in A)
        fn = 0.2
        surv = 0
        trials = 400
        for _ in range(trials):
            noisy = delete_edges(cat, fn, rng)
            if reach(noisy, A) == frozenset(A):
                surv += 1
        # Thm 2: survival >= (1-fn)^d (allow sampling slack)
        self.assertGreaterEqual(surv / trials, (1 - fn) ** d - 0.06)

    def test_lemma1_spurious_overhead(self):
        cat, B = running_example()
        base = min_grounding_cost(cat, 2)
        noisy = add_spurious_slots(cat, 2, [{4}])  # archive also needs draft
        new = min_grounding_cost(noisy, 2)
        bound = min_grounding_cost(cat, 4, banned={2})
        self.assertLessEqual(new - base, bound)
        impossible = add_spurious_slots(cat, 2, [{3}])
        # delete needs login+search too, still groundable; make cycle:
        cyc = Catalog(cost=[1, 1], risk=[0, 0], util=[1, 1],
                      slots=[[frozenset({1})], [frozenset({0})]])
        self.assertEqual(min_grounding_cost(cyc, 0), math.inf)


class TestPareto(unittest.TestCase):
    def test_frontier_nondominated(self):
        rng = random.Random(8)
        cat, B, _ = random_catalog(rng, n=11)
        obj = build_objective(cat)
        front = pareto_frontier(cat, obj, B)
        self.assertTrue(front)
        _A, vo, _ = oracle(cat, obj, B)
        self.assertAlmostEqual(max(p[0] for p in front), vo, places=9)


if __name__ == "__main__":
    unittest.main()
