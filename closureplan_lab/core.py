"""ClosurePlan toy simulation: risk-aware AND-OR precondition closure.

Reimplements the mechanisms of Chen et al., "ClosurePlan: Executable and
Least-Privilege Action-Space Compilation for Multi-Step Tool Planning via
AND-OR Precondition Closure" (arXiv:2612.24421) at toy scale with exact
oracles: executable grounding Reach(A), additive / coverage-calibrated
objectives with Effect-Typed OR fallback intents, exact enumeration,
local-coverage relaxation with lazy no-good cuts (CP-Exact analogue),
amortized closure packing + LP dual certificate (CP-Dual analogue),
certificate-gated adaptation (CP-Adapt), lossless active-set reduction,
and the greedy-failure / noise witness families of Theorems 1-2, Lemma 1.
Pure standard library.
"""
from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass, field


# ---------------------------------------------------------------- catalog
@dataclass
class Catalog:
    """Tools 0..n-1; slots[t] = list of provider sets (AND over slots,
    OR inside a slot); families = capability groups sharing a resource."""
    cost: list[int]
    risk: list[float]          # tiers in {0, .25, .6, 1}
    util: list[float]          # relevance-derived utility u_i >= 0
    slots: list[list[frozenset]] = field(default_factory=list)
    families: list[frozenset] = field(default_factory=list)
    names: list[str] = field(default_factory=list)

    def __post_init__(self):
        n = len(self.cost)
        if not self.slots:
            self.slots = [[] for _ in range(n)]
        if not self.names:
            self.names = [f"t{i}" for i in range(n)]

    @property
    def n(self):
        return len(self.cost)

    def providers_of(self, t):
        out = set()
        for s in self.slots[t]:
            out |= set(s)
        return out


def reach(cat: Catalog, A) -> frozenset:
    """Least fixed point Gamma_A^k(empty): grounded subset of A."""
    A = set(A)
    R = set()
    changed = True
    while changed:
        changed = False
        for t in A - R:
            if all(s & R for s in cat.slots[t]):
                R.add(t)
                changed = True
    return frozenset(R)


def levels(cat: Catalog, A=None):
    """Grounding level of each tool inside A (default all); inf if ungrounded."""
    A = set(range(cat.n)) if A is None else set(A)
    lev = {}
    R = set()
    k = 0
    while True:
        new = [t for t in A - R if all(s & R for s in cat.slots[t])]
        if not new:
            break
        for t in new:
            lev[t] = k
        R |= set(new)
        k += 1
    for t in A - R:
        lev[t] = math.inf
    return lev


def is_executable(cat, A):
    return reach(cat, A) == frozenset(A)


def missing_precond_rate(cat, A):
    """MPR: share of admitted tools' slots with no admitted provider (local)."""
    A = set(A)
    tot = miss = 0
    for t in A:
        for s in cat.slots[t]:
            tot += 1
            if not (s & A):
                miss += 1
    return miss / tot if tot else 0.0


def high_risk_exposure(cat, A):
    return sum(1 for i in A if cat.risk[i] >= 0.6)


def total_cost(cat, A):
    return sum(cat.cost[i] for i in A)


# ---------------------------------------------------------------- objective
@dataclass
class Objective:
    """J(A) = sum_i w_i + sum_{(h,v)} v * 1[A cap h != empty]."""
    w: list[float]
    intents: list[tuple[frozenset, float]] = field(default_factory=list)

    def value(self, A):
        A = set(A)
        return sum(self.w[i] for i in A) + sum(
            v for h, v in self.intents if h & A)


def build_objective(cat, lam=0.25, alpha=0.0, gamma=1.0, delta=0.15,
                    c_ref=150.0, use_fallback=True):
    """J_base (alpha=0, gamma=1) or J_cal (alpha=.5, gamma=.25) of Sec. 2.1.

    Effect-Typed OR: destructive (r=1) may fall back to any safer sibling;
    constructive write (r=.6) only to reversible staging (0<r<.6), never
    read-only.  Eligible peak utility moves into a disjunctive intent.
    Coverage calibration: u_i^(alpha)=u_i (c_i/c_ref)^alpha; mutation
    buckets score (1-gamma) max + gamma sum via telescoping intents.
    """
    n = cat.n
    ua = [cat.util[i] * (cat.cost[i] / c_ref) ** alpha for i in range(n)]
    w = [ua[i] - lam * cat.risk[i] for i in range(n)]
    intents = []
    transferred = set()
    if use_fallback:
        for g in cat.families:
            for i in sorted(g):
                if cat.risk[i] == 1.0:
                    S = [j for j in g if cat.risk[j] < 1.0]
                elif cat.risk[i] == 0.6:
                    S = [j for j in g if 0 < cat.risk[j] < 0.6]
                else:
                    continue
                if not S:
                    continue
                u_safe = max(ua[j] for j in S)
                if ua[i] - u_safe <= delta:
                    peak = max(ua[i], u_safe)
                    intents.append((frozenset({i} | set(S)), peak))
                    w[i] -= peak - 1e-5 * ua[i]
                    for j in S:
                        if ua[j] == u_safe:
                            w[j] -= peak
                            transferred.add(j)
                    transferred.add(i)
    if gamma < 1.0:
        buckets = []
        seen = set()
        for g in cat.families:
            b = [i for i in g if cat.risk[i] > 0 and i not in transferred]
            if len(b) >= 2:
                buckets.append(b)
                seen |= set(b)
        rest = [i for i in range(n)
                if cat.risk[i] > 0 and i not in transferred and i not in seen]
        if len(rest) >= 2:
            buckets.append(rest)
        for b in buckets:
            order = sorted(b, key=lambda i: -ua[i])
            for k, i in enumerate(order):
                nxt = ua[order[k + 1]] if k + 1 < len(order) else 0.0
                v = (1 - gamma) * (ua[i] - nxt)
                if v > 0:
                    intents.append((frozenset(order[:k + 1]), v))
                w[i] -= (1 - gamma) * ua[i]
    return Objective(w, intents)


# ---------------------------------------------------------------- oracles
def oracle(cat, obj, B, allowed=None):
    """Exact optimum over executable budget-feasible sets (2^n enumeration)."""
    idx = list(range(cat.n)) if allowed is None else sorted(allowed)
    best, bestA, cnt = -math.inf, frozenset(), 0
    for mask in range(1 << len(idx)):
        A = frozenset(idx[i] for i in range(len(idx)) if mask >> i & 1)
        if total_cost(cat, A) > B:
            continue
        if not is_executable(cat, A):
            continue
        v = obj.value(A)
        if v > best + 1e-12:
            best, bestA, cnt = v, A, 1
        elif abs(v - best) <= 1e-12:
            cnt += 1
    return bestA, best, cnt


def local_coverage_optimum(cat, obj, B, forbidden=()):
    """Optimum under local coverage x_t <= sum_{p in slot} x_p only
    (permits ungrounded self-supporting cycles), minus lazy cuts:
    each cut (U, P) forbids A superset U with A cap P empty."""
    best, bestA = -math.inf, frozenset()
    for mask in range(1 << cat.n):
        A = frozenset(i for i in range(cat.n) if mask >> i & 1)
        if total_cost(cat, A) > B:
            continue
        if any(U <= A and not (P & A) for U, P in forbidden):
            continue
        if any(not (s & A) for t in A for s in cat.slots[t]):
            continue
        v = obj.value(A)
        if v > best + 1e-12:
            best, bestA = v, A
    return bestA, best


def cp_exact_lazy(cat, obj, B):
    """CP-Exact analogue: solve local-coverage relaxation, cut each
    ungrounded core with a no-good cut, repeat.  Returns (A, value,
    rounds, first_relaxation_value)."""
    forbidden = []
    first = None
    rounds = 0
    while True:
        A, v = local_coverage_optimum(cat, obj, B, forbidden)
        rounds += 1
        if first is None:
            first = v
        U = set(A) - set(reach(cat, A))
        if not U:
            return A, v, rounds, first
        # Witness cut: each t in U has a slot s_t disjoint from Reach(A).
        # Any executable A' superset U grounds a first member of U whose
        # witness slot is hit from outside U, so A' must meet P.
        R = set(reach(cat, A))
        P = set()
        for t in U:
            for s in cat.slots[t]:
                if not (s & R):
                    P |= set(s) - U
                    break
        forbidden.append((frozenset(U), frozenset(P)))


# ---------------------------------------------------------------- LP bound
def _simplex_max(c, M, b):
    """max c.x s.t. M x <= b, x >= 0 (b >= 0).  Bland's rule tableau.
    Returns (value, x, dual mu >= 0 for the M-rows)."""
    m, n = len(M), len(c)
    # variables: x (n), slack (m); basis starts as slacks
    T = []
    for i in range(m):
        row = list(M[i]) + [1.0 if j == i else 0.0 for j in range(m)] + [b[i]]
        T.append(row)
    basis = [n + i for i in range(m)]
    obj = [-v for v in c] + [0.0] * m + [0.0]
    while True:
        enter = next((j for j in range(n + m) if obj[j] < -1e-11), None)
        if enter is None:
            break
        leave, best_ratio = None, math.inf
        for i in range(m):
            if T[i][enter] > 1e-11:
                ratio = T[i][-1] / T[i][enter]
                if ratio < best_ratio - 1e-11 or (
                        abs(ratio - best_ratio) <= 1e-11
                        and basis[i] < basis[leave]):
                    leave, best_ratio = i, ratio
        if leave is None:
            return math.inf, None, None
        piv = T[leave][enter]
        T[leave] = [v / piv for v in T[leave]]
        for i in range(m):
            if i != leave and abs(T[i][enter]) > 1e-14:
                f = T[i][enter]
                T[i] = [a - f * bb for a, bb in zip(T[i], T[leave])]
        if abs(obj[enter]) > 1e-14:
            f = obj[enter]
            obj = [a - f * bb for a, bb in zip(obj, T[leave])]
        basis[leave] = enter
    x = [0.0] * n
    for i, bv in enumerate(basis):
        if bv < n:
            x[bv] = T[i][-1]
    mu = [obj[n + i] for i in range(m)]  # reduced costs of slacks = duals
    return obj[-1], x, mu


def lp_relaxation(cat, obj, B):
    """LP relaxation of (3)-(5): variables x_i, y_h in [0,1].
    Returns (bound, dual_certificate U(mu) of Eq. (8) without fp margin)."""
    n, H = cat.n, len(obj.intents)
    c = list(obj.w) + [v for _, v in obj.intents]
    M, b = [], []
    M.append([float(cat.cost[i]) for i in range(n)] + [0.0] * H)
    b.append(float(B))
    for t in range(n):
        for s in cat.slots[t]:
            row = [0.0] * (n + H)
            row[t] = 1.0
            for p in s:
                row[p] -= 1.0
            M.append(row)
            b.append(0.0)
    for k, (h, _) in enumerate(obj.intents):
        row = [0.0] * (n + H)
        row[n + k] = 1.0
        for i in h:
            row[i] -= 1.0
        M.append(row)
        b.append(0.0)
    for j in range(n + H):
        row = [0.0] * (n + H)
        row[j] = 1.0
        M.append(row)
        b.append(1.0)
    val, _x, mu = _simplex_max(c, M, b)
    # Eq. (8): U(mu) = b.mu + sum_j max(0, (w - M^T mu)_j)
    cert = sum(bi * mi for bi, mi in zip(b, mu))
    for j in range(n + H):
        cert += max(0.0, c[j] - sum(M[i][j] * mu[i] for i in range(len(M))))
    return val, cert


# ---------------------------------------------------------------- CP-Dual
def closure_bundle(cat, t, lam=0.25, allowed=None):
    """Cheapest acyclic grounding bundle B(t) (Algorithm 1 pass 1+2):
    per slot pick provider minimizing risk-adjusted bundle cost,
    providers must sit at a strictly lower level (acyclic)."""
    lev = levels(cat, allowed)
    memo = {}

    def bundle(x, stack):
        if x in memo:
            return memo[x]
        if x in stack or lev.get(x, math.inf) == math.inf:
            return None
        stack = stack | {x}
        out = {x}
        for s in cat.slots[x]:
            cands = []
            for p in s:
                if lev.get(p, math.inf) < lev.get(x, math.inf):
                    bp = bundle(p, stack)
                    if bp is not None and x not in bp:
                        cands.append(bp)
            if not cands:
                memo[x] = None
                return None
            out |= min(cands, key=lambda bp: sum(
                cat.cost[j] * (1 + lam * cat.risk[j]) for j in bp))
        memo[x] = frozenset(out)
        return memo[x]

    return bundle(t, frozenset())


def cp_dual(cat, obj, B, lam=0.25):
    """Amortized closure packing: repeatedly add the bundle with best
    marginal J per marginal token; then safe-swap pass."""
    A = set()
    while True:
        best, best_ratio = None, 0.0
        base = obj.value(A)
        for t in range(cat.n):
            if t in A:
                continue
            bun = closure_bundle(cat, t, lam)
            if bun is None:
                continue
            add = bun - A
            dc = total_cost(cat, add)
            if not add or total_cost(cat, A) + dc > B:
                continue
            dj = obj.value(A | add) - base
            if dj > 0 and dj / dc > best_ratio:
                best, best_ratio = add, dj / dc
        if best is None:
            break
        A |= best
    A = safe_swap(cat, obj, B, A)
    return frozenset(A)


def safe_swap(cat, obj, B, A):
    A = set(A)
    improved = True
    while improved:
        improved = False
        for h, _v in obj.intents:
            for i in list(A & set(h)):
                for j in h:
                    if cat.risk[j] < cat.risk[i] and j not in A:
                        cand = (A - {i}) | {j}
                        if total_cost(cat, cand) <= B and \
                                is_executable(cat, cand) and \
                                obj.value(cand) > obj.value(A) + 1e-12:
                            A = cand
                            improved = True
    return frozenset(A)


def cp_adapt(cat, obj, B, tau=0.05, lam=0.25):
    """Certificate gate: accept CP-Dual iff L >= (1-tau) U(mu), else
    escalate to exact.  Returns (A, value, escalated, bound)."""
    A = cp_dual(cat, obj, B, lam)
    L = obj.value(A)
    _val, U = lp_relaxation(cat, obj, B)
    if U <= 0 and L >= 0 or L >= (1 - tau) * U:
        return A, L, False, U
    Ae, ve, _ = oracle(cat, obj, B)
    if ve >= L:
        return Ae, ve, True, U
    return A, L, True, U


# ---------------------------------------------------------------- baselines
def flat_topk(cat, B, key=None):
    order = sorted(range(cat.n),
                   key=lambda i: -(key(i) if key else cat.util[i]))
    A, spent = set(), 0
    for i in order:
        if spent + cat.cost[i] <= B:
            A.add(i)
            spent += cat.cost[i]
    return frozenset(A)


def greedy_single_item(cat, obj, B):
    """Single-item greedy on Phi(S)=J(Reach(S)): picks by marginal Phi
    per token, ignoring that a prerequisite alone grounds nothing."""
    S = set()
    while True:
        base = obj.value(reach(cat, S))
        best, best_ratio = None, 0.0
        for i in range(cat.n):
            if i in S or total_cost(cat, S) + cat.cost[i] > B:
                continue
            dj = obj.value(reach(cat, S | {i})) - base
            if dj > 0 and dj / cat.cost[i] > best_ratio:
                best, best_ratio = i, dj / cat.cost[i]
        if best is None:
            break
        S.add(best)
    return reach(cat, S)


def greedy_closure(cat, obj, B, lam=0.25):
    """Matched greedy: per-slot cheapest-provider closure bundles,
    added in utility-density order of the target (no amortization
    across slots beyond the bundle itself)."""
    A = set()
    order = sorted(range(cat.n), key=lambda i: -cat.util[i] / cat.cost[i])
    for t in order:
        if t in A:
            continue
        bun = closure_bundle(cat, t, lam)
        if bun is None:
            continue
        add = bun - A
        if total_cost(cat, A) + total_cost(cat, add) <= B and \
                obj.value(A | add) > obj.value(A):
            A |= add
    return frozenset(A)


def bfs_closure(cat, B, frac=0.5):
    """Graph-BFS-Closure analogue: top relevance tools within frac*B,
    then BFS-add one cheapest provider per open slot until budget."""
    A = set(flat_topk(cat, int(B * frac)))
    queue = list(A)
    while queue:
        t = queue.pop(0)
        for s in cat.slots[t]:
            if not (s & A):
                p = min(s, key=lambda j: cat.cost[j])
                if total_cost(cat, A) + cat.cost[p] <= B:
                    A.add(p)
                    queue.append(p)
    return frozenset(A)


def atomic_closure(cat, B):
    """Top relevance tools whose FULL provider closure (all providers,
    recursively) fits; executable but bloated."""
    def full(t, seen):
        out = {t}
        for s in cat.slots[t]:
            for p in s:
                if p not in seen:
                    out |= full(p, seen | out)
        return out
    A = set()
    for t in sorted(range(cat.n), key=lambda i: -cat.util[i]):
        if t in A:
            continue
        cl = full(t, set())
        if total_cost(cat, A | cl) <= B:
            A |= cl
    return frozenset(A)


def risk_filter(cat, B, cap=0.25):
    sub = [i for i in range(cat.n) if cat.risk[i] <= cap]
    A, spent = set(), 0
    for i in sorted(sub, key=lambda i: -cat.util[i]):
        if spent + cat.cost[i] <= B:
            A.add(i)
            spent += cat.cost[i]
    return frozenset(A)


def local_search(cat, obj, B, A, rounds=200):
    """Swap/add/drop hill climbing on executable sets."""
    A = set(reach(cat, A))
    for _ in range(rounds):
        cur = obj.value(A)
        best, best_v = None, cur
        cands = []
        for i in range(cat.n):
            if i not in A:
                bun = closure_bundle(cat, i)
                if bun:
                    cands.append(A | set(bun))
        for i in list(A):
            cands.append(reach(cat, A - {i}))
            for j in range(cat.n):
                if j not in A:
                    bun = closure_bundle(cat, j)
                    if bun:
                        cands.append(reach(cat, (A - {i}) | set(bun)))
        for cand in cands:
            if total_cost(cat, cand) <= B and is_executable(cat, cand):
                v = obj.value(cand)
                if v > best_v + 1e-12:
                    best, best_v = set(cand), v
        if best is None:
            break
        A = best
    return frozenset(A)


# ---------------------------------------------------------------- reduction
def active_set(cat, pool):
    """A(q) = Clos(pool u Subs(pool)): siblings + transitive providers."""
    A = set(pool)
    for g in cat.families:
        if g & A:
            A |= set(g)
    changed = True
    while changed:
        changed = False
        for t in list(A):
            for p in cat.providers_of(t):
                if p not in A:
                    A.add(p)
                    changed = True
    return frozenset(A)


def prune_dominated(cat, active, pool, obj=None):
    """Drop zero-utility providers dominated by an active tool with
    <= cost, <= risk, superset of provided slots, subset preconditions."""
    def provided(i):
        return frozenset((t, k) for t in range(cat.n)
                         for k, s in enumerate(cat.slots[t]) if i in s)
    intent_members = set()
    if obj is not None:
        for h, _v in obj.intents:
            intent_members |= set(h)
    keep = set(active)
    for p in sorted(active):
        if p in pool or cat.util[p] > 0 or p in intent_members:
            continue
        for q in active:
            if q == p or q not in keep:
                continue
            if cat.cost[q] <= cat.cost[p] and cat.risk[q] <= cat.risk[p] \
                    and provided(p) <= provided(q) \
                    and cat.providers_of(q) <= cat.providers_of(p) \
                    and len(cat.slots[q]) <= len(cat.slots[p]):
                keep.discard(p)
                break
    return frozenset(keep)


# ---------------------------------------------------------------- families
def running_example():
    # login, search, archive, delete, draft ; archive/delete need token+id
    cat = Catalog(
        cost=[60, 50, 80, 70, 75],
        risk=[0.0, 0.0, 0.25, 1.0, 0.25],
        util=[0.05, 0.08, 0.90, 0.95, 0.40],
        slots=[[], [], [frozenset({0}), frozenset({1})],
               [frozenset({0}), frozenset({1})],
               [frozenset({0}), frozenset({1})]],
        families=[frozenset({2, 3, 4})],
        names=["login", "search", "archive", "delete", "draft"])
    return cat, 200


def thm1_single_item(eps=0.01, U=1.0, B=10):
    # p (u=0,c=B-1) grounds t (u=U,c=1); decoy d (u=eps,c=1)
    cat = Catalog(cost=[B - 1, 1, 1], risk=[0, 0, 0], util=[0.0, U, eps],
                  slots=[[], [frozenset({0})], []],
                  names=["provider", "target", "decoy"])
    return cat, B


def thm1_shared_provider(eps=0.01):
    # B=4; t c=1 u=1 slots {p,a},{p,b}; p c=3; a,b c=2; decoy c=1 u=eps
    cat = Catalog(cost=[3, 2, 2, 1, 1], risk=[0] * 5,
                  util=[0.0, 0.0, 0.0, 1.0, eps],
                  slots=[[], [], [],
                         [frozenset({0, 1}), frozenset({0, 2})], []],
                  names=["shared_p", "a", "b", "target", "decoy"])
    return cat, 4


def self_supporting_cycle(k=3, decoy_util=0.4):
    # ring: each tool needs the next; local coverage satisfied, Reach empty
    slots = [[frozenset({(i + 1) % k})] for i in range(k)] + [[]]
    cat = Catalog(cost=[1] * (k + 1), risk=[0.0] * (k + 1),
                  util=[1.0] * k + [decoy_util], slots=slots,
                  names=[f"ring{i}" for i in range(k)] + ["grounded"])
    return cat, k


def random_catalog(rng, n=16, depth=4, slot_p=0.45, or_p=0.35,
                   cycle_p=0.0, fam_p=0.3, needed_frac=0.35):
    """Layered catalog with a planted needed set: needed tools get low
    relevance prerequisites (auth-like), decoys get high relevance."""
    layer = [rng.randrange(depth) for _ in range(n)]
    cost = [rng.randint(20, 160) for _ in range(n)]
    risk = [rng.choice([0.0, 0.0, 0.25, 0.6, 1.0]) for _ in range(n)]
    slots = []
    for t in range(n):
        lower = [i for i in range(n) if layer[i] < layer[t]]
        ts = []
        if lower and rng.random() < slot_p + 0.25 * layer[t]:
            for _ in range(rng.randint(1, 2)):
                prov = {rng.choice(lower)}
                if rng.random() < or_p and len(lower) > 1:
                    prov.add(rng.choice(lower))
                ts.append(frozenset(prov))
        if cycle_p and rng.random() < cycle_p:
            others = [i for i in range(n) if i != t]
            ts.append(frozenset({rng.choice(others)}))
        slots.append(ts)
    families = []
    pool = list(range(n))
    rng.shuffle(pool)
    i = 0
    while i + 2 < n and rng.random() < 0.9:
        size = rng.randint(2, 3)
        g = frozenset(pool[i:i + size])
        if rng.random() < fam_p + 0.4:
            families.append(g)
            # make family a risk ladder
            for rank, member in enumerate(sorted(g)):
                risk[member] = [0.25, 0.6, 1.0][min(rank, 2)]
        i += size
    needed = set(rng.sample(range(n), max(2, int(n * needed_frac))))
    # close needed under one provider per slot
    changed = True
    while changed:
        changed = False
        for t in list(needed):
            for s in slots[t]:
                if not (s & needed):
                    needed.add(rng.choice(sorted(s)))
                    changed = True
    util = []
    for i in range(n):
        if i in needed and slots[i]:
            util.append(rng.uniform(0.5, 1.0))       # targets: relevant
        elif i in needed:
            util.append(rng.uniform(0.0, 0.15))      # prerequisites: dull
        else:
            util.append(rng.uniform(0.1, 0.95))      # decoys: shiny
    cat = Catalog(cost=cost, risk=risk, util=util, slots=slots,
                  families=families)
    budget = int(0.55 * sum(cost))
    return cat, budget, frozenset(needed)


def delete_edges(cat, fn, rng):
    """Each provider edge deleted independently w.p. fn (Theorem 2)."""
    slots = []
    for t in range(cat.n):
        ts = []
        for s in cat.slots[t]:
            kept = frozenset(p for p in s if rng.random() >= fn)
            if kept:
                ts.append(kept)
        slots.append(ts)
    return Catalog(cost=list(cat.cost), risk=list(cat.risk),
                   util=list(cat.util), slots=slots,
                   families=list(cat.families), names=list(cat.names))


def add_spurious_slots(cat, t, spurious):
    slots = [list(s) for s in cat.slots]
    slots[t] = slots[t] + [frozenset(s) for s in spurious]
    return Catalog(cost=list(cat.cost), risk=list(cat.risk),
                   util=list(cat.util), slots=slots,
                   families=list(cat.families), names=list(cat.names))


def min_grounding_cost(cat, t, banned=frozenset()):
    """Cheapest executable set containing t (exact, small n)."""
    best = math.inf
    for mask in range(1 << cat.n):
        A = {i for i in range(cat.n) if mask >> i & 1}
        if t not in A or A & set(banned):
            continue
        if is_executable(cat, A):
            best = min(best, total_cost(cat, A))
    return best


def pareto_frontier(cat, obj, B):
    """Nondominated (J, -HRE, -cost) executable budget sets."""
    pts = []
    for mask in range(1 << cat.n):
        A = frozenset(i for i in range(cat.n) if mask >> i & 1)
        if total_cost(cat, A) > B or not is_executable(cat, A):
            continue
        pts.append((obj.value(A), -high_risk_exposure(cat, A),
                    -total_cost(cat, A), A))
    front = []
    for p in pts:
        if not any(q[0] >= p[0] and q[1] >= p[1] and q[2] >= p[2]
                   and q[:3] != p[:3] for q in pts):
            front.append(p)
    return front
