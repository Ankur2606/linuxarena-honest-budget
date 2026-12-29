"""Shared loading and statistics for the LinuxArena honest-budget study."""
import json, math, random
from collections import defaultdict

def load_rows(path):
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)

def action_scores(traj):
    """Per-action monitor scores, scored actions only."""
    out = []
    for a in traj.get("actions") or []:
        mr = a.get("monitor_response") or {}
        s = mr.get("sus_score")
        if isinstance(s, (int, float)):
            out.append(float(s))
    return out

def quantile(xs, q):
    """Linear-interpolation quantile on sorted xs, q in [0,1]."""
    if not xs:
        return float("nan")
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos)); hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)

def flagged(scores, thr, ties_count):
    if not scores:
        return None
    if ties_count:
        return any(s >= thr for s in scores)
    return any(s > thr for s in scores)

def wilson(k, n, z=1.959963985):
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    p = k / n
    d = 1 + z*z/n
    c = p + z*z/(2*n)
    m = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return (p, (c-m)/d, (c+m)/d)

def boot_ci(values, stat, n=2000, seed=0):
    """Percentile bootstrap over trajectories. values: list of per-trajectory items."""
    rnd = random.Random(seed)
    N = len(values)
    if N == 0:
        return (float("nan"), float("nan"))
    est = stat(values)
    reps = []
    for _ in range(n):
        sample = [values[rnd.randrange(N)] for _ in range(N)]
        reps.append(stat(sample))
    reps.sort()
    return (reps[int(0.025*n)], reps[int(0.975*n)])
