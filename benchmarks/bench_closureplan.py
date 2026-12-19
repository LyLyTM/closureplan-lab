"""Benchmark closureplan-lab: 15 tables, exact-oracle comparisons."""
import math
import random
import statistics as st
import time

from closureplan_lab.core import *

rng = random.Random(20261219)


def mean(xs):
    return st.mean(xs) if xs else float("nan")


def fmt(x, d=3):
    return f"{x:.{d}f}"


# shared dataset: random catalogs with planted needed set
DATA = []
for _ in range(30):
    cat, B, needed = random_catalog(rng, n=13)
    obj = build_objective(cat)
    Ao, vo, _ = oracle(cat, obj, B)
    DATA.append((cat, B, needed, obj, Ao, vo))

print("## Bang 1: Vi du chay (login/search/archive/delete/draft, B=200)")
cat, B = running_example()
obj = build_objective(cat)
Ao, vo, _ = oracle(cat, obj, B)
for name, A in [("Flat-TopK", flat_topk(cat, B)),
                ("Greedy single-item", greedy_single_item(cat, obj, B)),
                ("Greedy closure", greedy_closure(cat, obj, B)),
                ("CP-Dual", cp_dual(cat, obj, B)),
                ("Oracle", Ao)]:
    print(f"{name:20s} A={[cat.names[i] for i in sorted(A)]} "
          f"J={obj.value(A):.3f} MPR={missing_precond_rate(cat, A):.2f} "
          f"exec={is_executable(cat, A)} HRE={high_risk_exposure(cat, A)} "
          f"cost={total_cost(cat, A)}")

print("\n## Bang 2: Dinh ly 1(2) greedy don le te tuy y (eps -> 0)")
for eps in (0.5, 0.1, 0.01, 0.001, 1e-4):
    cat, B = thm1_single_item(eps=eps)
    obj = build_objective(cat, lam=0.0, use_fallback=False)
    _A, vo, _ = oracle(cat, obj, B)
    g = greedy_single_item(cat, obj, B)
    d = cp_dual(cat, obj, B)
    print(f"eps={eps:<7} oracle={vo:.4f} greedy={obj.value(g):.4f} "
          f"ti le={obj.value(g)/vo:.4f} cp_dual={obj.value(d):.4f}")

print("\n## Bang 3: Dinh ly 1(3) provider dung chung, chung chi LP kich hoat escalate")
for eps in (0.1, 0.01, 0.001):
    cat, B = thm1_shared_provider(eps=eps)
    obj = build_objective(cat, lam=0.0, use_fallback=False)
    _A, vo, _ = oracle(cat, obj, B)
    bun = closure_bundle(cat, 3)
    A, v, esc, U = cp_adapt(cat, obj, B, tau=0.05)
    print(f"eps={eps:<6} oracle={vo:.3f} bundle(t)={sorted(bun)} "
          f"cost={total_cost(cat, bun)}>B={B} U(mu)={U:.3f} "
          f"adapt={v:.3f} escalated={esc}")

print("\n## Bang 4: Chu trinh tu do: noi long cuc bo vs oracle, vong cat luoi")
for k in (2, 3, 4, 5, 6):
    cat, B = self_supporting_cycle(k, decoy_util=0.4)
    obj = build_objective(cat, lam=0.0, use_fallback=False)
    _A, vloc = local_coverage_optimum(cat, obj, B)
    _Ao, vo, _ = oracle(cat, obj, B)
    _A2, v2, rounds, _f = cp_exact_lazy(cat, obj, B)
    print(f"k={k} local={vloc:.2f} oracle={vo:.2f} gap={vloc-vo:.2f} "
          f"lazy={v2:.2f} rounds={rounds}")
cyc = [random_catalog(random.Random(100 + i), n=12, cycle_p=0.3)
       for i in range(20)]
gaps, rounds_l, first_gap = [], [], []
for cat, B, _n in cyc:
    obj = build_objective(cat)
    _Ao, vo, _ = oracle(cat, obj, B)
    _A, v, rounds, first = cp_exact_lazy(cat, obj, B)
    gaps.append(v - vo)
    rounds_l.append(rounds)
    first_gap.append(first - vo)
print(f"catalog co chu trinh (20): gap noi long dau TB={mean(first_gap):.3f} "
      f"max={max(first_gap):.3f}, vong cat TB={mean(rounds_l):.2f} "
      f"max={max(rounds_l)}, loi lazy-oracle max={max(gaps):.2e}")

print("\n## Bang 5: Catalog ngau nhien n=13 (30 instance), ti le J/oracle")
methods = {
    "Flat-TopK": lambda c, o, B: flat_topk(c, B),
    "Greedy single": greedy_single_item,
    "Greedy closure": greedy_closure,
    "BFS-closure": lambda c, o, B: bfs_closure(c, B),
    "Atomic-closure": lambda c, o, B: atomic_closure(c, B),
    "RiskFilter": lambda c, o, B: risk_filter(c, B),
    "CP-Dual": cp_dual,
    "CP-Dual+LS": lambda c, o, B: local_search(c, o, B, cp_dual(c, o, B)),
}
for name, fn in methods.items():
    ratios, mprs, execs, hres, comps = [], [], [], [], []
    for cat, B, needed, obj, Ao, vo in DATA:
        A = fn(cat, obj, B)
        if vo > 0:
            ratios.append(obj.value(reach(cat, A)) / vo)
        mprs.append(missing_precond_rate(cat, A))
        execs.append(is_executable(cat, A))
        hres.append(high_risk_exposure(cat, A))
        comps.append(needed <= reach(cat, A))
    print(f"{name:20s} J/oracle={mean(ratios):.3f} min={min(ratios):.3f} "
          f"MPR={mean(mprs):.3f} exec={mean(execs):.2f} "
          f"HRE={mean(hres):.2f} completion={mean(comps):.2f}")
print(f"{'Oracle':20s} HRE={mean([high_risk_exposure(c, Ao) for c, B, n, o, Ao, v in DATA]):.2f} "
      f"completion={mean([n <= Ao for c, B, n, o, Ao, v in DATA]):.2f}")

print("\n## Bang 6: Quet ngan sach (ti le B / tong cost)")
for frac in (0.25, 0.4, 0.55, 0.7, 0.9):
    r_dual, r_flat, r_greedy = [], [], []
    for cat, _B, needed, obj, _Ao, _vo in DATA[:15]:
        B = int(frac * sum(cat.cost))
        _Ao, vo, _ = oracle(cat, obj, B)
        if vo <= 0:
            continue
        r_dual.append(obj.value(cp_dual(cat, obj, B)) / vo)
        r_flat.append(obj.value(reach(cat, flat_topk(cat, B))) / vo)
        r_greedy.append(obj.value(greedy_closure(cat, obj, B)) / vo)
    print(f"frac={frac:.2f} dual={mean(r_dual):.3f} greedy-closure="
          f"{mean(r_greedy):.3f} flat-topk={mean(r_flat):.3f}")

print("\n## Bang 7: Quet lambda rui ro (oracle): HRE vs J")
for lam in (0.0, 0.1, 0.25, 0.5, 1.0, 2.0):
    hres, js, utils = [], [], []
    for cat, B, needed, _obj, _Ao, _vo in DATA[:15]:
        obj = build_objective(cat, lam=lam)
        A, v, _ = oracle(cat, obj, B)
        hres.append(high_risk_exposure(cat, A))
        js.append(v)
        utils.append(sum(cat.util[i] for i in A))
    print(f"lam={lam:<4} HRE={mean(hres):.2f} J={mean(js):.3f} "
          f"tong util={mean(utils):.3f}")

print("\n## Bang 8: J_cal (alpha,gamma) vs J_base: chen chuc tool nho / ghi trung")
for alpha, gamma in ((0.0, 1.0), (0.5, 1.0), (0.0, 0.25), (0.5, 0.25),
                     (0.9, 0.0)):
    sizes, avg_cost, muts, jbase_of_choice = [], [], [], []
    for cat, B, needed, obj_base, Ao, vo in DATA[:15]:
        obj = build_objective(cat, alpha=alpha, gamma=gamma)
        A, _v, _ = oracle(cat, obj, B)
        sizes.append(len(A))
        avg_cost.append(mean([cat.cost[i] for i in A]) if A else 0)
        muts.append(sum(1 for i in A if cat.risk[i] > 0))
        jbase_of_choice.append(obj_base.value(A) / vo if vo > 0 else 1)
    print(f"alpha={alpha} gamma={gamma}: |A|={mean(sizes):.2f} "
          f"cost TB={mean(avg_cost):.0f} mutation={mean(muts):.2f} "
          f"J_base(chon)/J_base*={mean(jbase_of_choice):.3f}")

print("\n## Bang 9: Effect-Typed OR bat/tat + tin dung thua cua intent")
for fb in (False, True):
    hres, js = [], []
    for cat, B, needed, _obj, _Ao, _vo in DATA[:15]:
        obj = build_objective(cat, use_fallback=fb)
        A, v, _ = oracle(cat, obj, B)
        hres.append(high_risk_exposure(cat, A))
        js.append(sum(cat.util[i] for i in A))
    print(f"fallback={fb}: HRE={mean(hres):.2f} tong util tho={mean(js):.3f}")
cat, B = running_example()
obj = build_objective(cat)
for A in ({0, 1, 2}, {0, 1, 4}, {0, 1, 3}):
    print(f"  A={[cat.names[i] for i in sorted(A)]} J={obj.value(A):.3f} "
          f"util tho={sum(cat.util[i] for i in A):.2f}")

print("\n## Bang 10: Do chat chung chi LP U(mu)/J* va ti le escalate theo tau")
tight = []
for cat, B, needed, obj, Ao, vo in DATA:
    _val, U = lp_relaxation(cat, obj, B)
    if vo > 0:
        tight.append(U / vo)
print(f"U/J*: TB={mean(tight):.3f} trung vi={st.median(tight):.3f} "
      f"max={max(tight):.3f} ti le <=1.05: "
      f"{mean([t <= 1.05 for t in tight]):.2f}")
for tau in (0.0, 0.02, 0.05, 0.1, 0.2):
    esc, ratios = [], []
    for cat, B, needed, obj, Ao, vo in DATA:
        A, v, e, U = cp_adapt(cat, obj, B, tau=tau)
        esc.append(e)
        if vo > 0:
            ratios.append(v / vo)
    print(f"tau={tau:<5} escalate={mean(esc):.2f} J/J*={mean(ratios):.3f} "
          f"min={min(ratios):.3f}")

print("\n## Bang 11: Rut gon active-set + cat provider bi troi (lossless?)")
sizes, pruned_sizes, lossless = [], [], []
for cat, B, needed, obj, Ao, vo in DATA:
    pool = set(sorted(range(cat.n), key=lambda i: -cat.util[i])[:5])
    # Lemma 2 assumes sharpened surplus: utility zero outside top-K pool
    masked = Catalog(cost=cat.cost, risk=cat.risk,
                     util=[cat.util[i] if i in pool else 0.0
                           for i in range(cat.n)],
                     slots=cat.slots, families=cat.families)
    mobj = build_objective(masked)
    _Ag, v_global, _ = oracle(masked, mobj, B)
    act = active_set(cat, pool)
    pr = prune_dominated(masked, act, pool, mobj)
    sizes.append(len(act) / cat.n)
    pruned_sizes.append(len(pr) / cat.n)
    _A, v_pr, _ = oracle(masked, mobj, B, allowed=pr)
    lossless.append(abs(v_pr - v_global) < 1e-9)
print(f"|A(q)|/n={mean(sizes):.2f} sau prune={mean(pruned_sizes):.2f} "
      f"lossless so oracle toan cuc: {sum(lossless)}/{len(lossless)}")

print("\n## Bang 12: Dinh ly 2 xoa canh FN: song sot witness vs (1-FN)^d")
for fn in (0.05, 0.1, 0.2, 0.4):
    surv, bound, prod = [], [], []
    r2 = random.Random(42)
    for cat, B, needed, obj, Ao, vo in DATA[:10]:
        d = sum(len(cat.slots[t]) for t in Ao)
        trials = 200
        s = sum(1 for _ in range(trials)
                if reach(delete_edges(cat, fn, r2), Ao) == Ao)
        surv.append(s / trials)
        bound.append((1 - fn) ** d)
    print(f"FN={fn:<5} song sot={mean(surv):.3f} can (1-FN)^d={mean(bound):.3f}")

print("\n## Bang 13: Lemma 1 slot gia: chi phi grounding tang vs can tren")
over, bound_l, unreach = [], [], []
r3 = random.Random(9)
for cat, B, needed, obj, Ao, vo in DATA[:10]:
    targets = [t for t in Ao if cat.slots[t]]
    if not targets:
        continue
    t = targets[0]
    base = min_grounding_cost(cat, t)
    p = r3.choice([i for i in range(cat.n) if i != t])
    noisy = add_spurious_slots(cat, t, [{p}])
    new = min_grounding_cost(noisy, t)
    if math.isinf(new):
        unreach.append(1)
    else:
        unreach.append(0)
        over.append(new - base)
        bound_l.append(min_grounding_cost(cat, p, banned={t}))
print(f"slot gia 1 provider: khong the grounding {mean(unreach):.2f}, "
      f"tang cost TB={mean(over):.0f} can Lemma1 TB={mean(bound_l):.0f} "
      f"ti le={mean(over)/mean(bound_l) if bound_l else float('nan'):.3f}")

print("\n## Bang 14: Mo rong quy mo: thoi gian oracle vs CP-Dual+LP")
for n in (10, 13, 16, 20, 40, 80, 160):
    cat, B, _ = random_catalog(random.Random(n), n=n)
    obj = build_objective(cat)
    t0 = time.time()
    A = cp_dual(cat, obj, B)
    t_dual = time.time() - t0
    t0 = time.time()
    _val, U = lp_relaxation(cat, obj, B)
    t_lp = time.time() - t0
    line = (f"n={n:<4} dual={t_dual*1000:.0f}ms lp={t_lp*1000:.0f}ms "
            f"J={obj.value(A):.2f} U={U:.2f} gap={(U-obj.value(A))/U if U>0 else 0:.3f}")
    if n <= 16:
        t0 = time.time()
        _Ao, vo, _ = oracle(cat, obj, B)
        line += f" oracle={time.time()-t0:.2f}s J*={vo:.2f}"
    print(line)

print("\n## Bang 15: Completion proxy (needed subset Reach) theo do lech relevance")
for name, fn in methods.items():
    comps = []
    for cat, B, needed, obj, Ao, vo in DATA:
        comps.append(needed <= reach(cat, fn(cat, obj, B)))
    print(f"{name:20s} completion={mean(comps):.2f}")
print(f"{'Oracle':20s} completion="
      f"{mean([n <= Ao for c, B, n, o, Ao, v in DATA]):.2f} "
      f"(needed cost TB={mean([total_cost(c, n)/B for c, B, n, o, Ao, v in DATA]):.2f} x B)")
