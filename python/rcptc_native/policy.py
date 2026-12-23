"""Admission and per-step selection. All budgets are bytes and times are seconds."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Profile:
    weights: str
    kv: str
    tp: int
    max_context: int
    fixed_bytes: tuple
    seconds_per_token: float
    quality_passed: bool

    def need(self, context):
        # Qwen4 trunk, 10 QSA layers x 2 heads. Includes index keys.
        if self.kv not in ('bf16', 'i4r') or len(self.fixed_bytes)!=self.tp:
            raise ValueError('unknown profile layout')
        kv = context*20*(260 if self.kv=='i4r' else 1024)
        index = ((context+3)//4)*10*256
        return (self.fixed_bytes[0]+kv+index, *self.fixed_bytes[1:])


def select(profiles, context, budgets):
    if not 0<context<=1048576 or not budgets:
        raise ValueError('invalid admission request')
    candidates = []
    for p in profiles:
        if (p.quality_passed is True and p.tp==len(budgets) and p.max_context>=context
                and 0<p.seconds_per_token<math.inf and min(p.fixed_bytes)>=0
                and all(n<=b for n, b in zip(p.need(context), budgets))):
            candidates.append(p)
    if not candidates:
        raise BufferError('no qualified profile fits this context')
    return min(candidates, key=lambda p:p.seconds_per_token)


class Policy:
    """Only validated depths can displace greedy. Timing includes verification and rollback."""
    def __init__(self, baseline_s, min_samples=4, margin=0.05):
        if not 0<baseline_s<math.inf or min_samples<1 or not 0<=margin<1:
            raise ValueError('invalid policy')
        self.cost = {0: baseline_s}
        self.samples, self.banned = {}, set()
        self.minimum, self.margin = min_samples, margin
        self.last, self.held = 0, 0

    def observe(self, depth, seconds, submitted, equal):
        if depth not in (0, 1, 2, 3) or submitted<=0 or not 0<seconds<math.inf:
            raise ValueError('invalid policy sample')
        if not equal:
            if depth==0:
                raise ValueError('unstable baseline')
            self.banned.add(depth)
            self.cost.pop(depth, None)
            return
        count, total, tokens = self.samples.get(depth, (0, 0, 0))
        self.samples[depth] = count+1, total+seconds, tokens+submitted
        if count+1>=self.minimum and depth not in self.banned:
            self.cost[depth] = (total+seconds)/(tokens+submitted)

    def choose(self, max_rows, remaining):
        if min(max_rows, remaining)<1:
            raise BufferError('no verifier row available')
        available = {d:c for d, c in self.cost.items() if d<min(max_rows, remaining)}
        target = min(available, key=available.get)
        if self.last in available and (self.held<self.minimum or
                                       available[target]>=available[self.last]*(1-self.margin)):
            target = self.last
        self.held = self.held+1 if target==self.last else 1
        self.last = target
        return target


def calibrated(report, key, context):
    """Admit measured depths only within the matching short-query experiment."""
    if report.get('schema')!=1 or report.get('key')!=key:
        raise ValueError('incompatible calibration identity')
    if not 0<context<=report['max_context']:
        raise ValueError('context outside calibration range')
    policy = Policy(report['baseline_s'], min_samples=3)
    for row in report['samples']:
        if row['depth'] not in (1, 3):
            raise ValueError('unknown calibrated depth')
        good = row['same'] is True and report['holdout'].get(str(row['depth'])) is True
        policy.observe(row['depth'], row['seconds'], row['tokens'], good)
    return policy
