"""Experimental early QSA index providers. Predictions never replace the model selection."""
from collections import Counter
from dataclasses import dataclass
from typing import Callable
import json
from time import perf_counter_ns
import torch
from .attention import norm, rope
from .numerics import linear
from .paging import Page

QSA_LAYERS = tuple(range(3, 40, 4))


@dataclass(frozen=True)
class IndexInput:
    """One live query, complete historical groups only. Layer numbers are zero-based."""
    source: int
    target: int
    position: int
    hidden: torch.Tensor
    keys: torch.Tensor
    count: int


def project(query, weights, read_hc):
    """Apply the frozen target HC and index projections to the earlier residual."""
    x, _ = read_hc(query.hidden, weights, 'attn_')
    q = linear(x, weights['qsa_qk']).view(1, 5, 128)[:, :4]
    pos = torch.tensor([query.position], device=x.device)
    q = rope(norm(q, weights['qsa_q_norm']), pos)
    scores = (q.float() @ query.keys.T.float()).relu().sum(1)
    return scores[0].argsort(descending=True, stable=True)[:query.count]


def checked_groups(values, count, available):
    if isinstance(values, torch.Tensor):
        values = values.tolist()
    groups = tuple(values)
    if (len(groups)>count or any(type(g) is not int or not 0<=g<available for g in groups)
            or len(set(groups))!=len(groups)):
        raise ValueError('expected unique complete historical QSA group IDs within the budget')
    return groups


class Lookahead:
    """One experiment per executor. Keep in-flight predictions local to a single step."""
    def __init__(self, distance, *, mode='shadow', predictor='project', topk=512,
                 targets=None, max_pages=4, on_predict: Callable | None=None, trace: Callable | None=None):
        if type(distance) is not int or not 1<=distance<=39:
            raise ValueError('lookahead must span 1 to 39 trunk layers')
        if mode not in ('shadow', 'prefetch'):
            raise ValueError('expected shadow or prefetch')
        if not callable(predictor) and predictor not in ('project', 'recent'):
            raise ValueError('unknown KV index provider')
        if type(topk) is not int or not 1<=topk<=512 or type(max_pages) is not int or max_pages<1:
            raise ValueError('invalid group or page budget')
        layers = tuple(t for t in QSA_LAYERS if t>=distance) if targets is None else tuple(targets)
        if (not layers or any(type(t) is not int or t not in QSA_LAYERS or t<distance for t in layers)
                or len(set(layers))!=len(layers)):
            raise ValueError('expected unique reachable QSA target layers (3,7,...,39)')
        self.sources = {t-distance:t for t in layers}
        self.distance, self.mode, self.predictor = distance, mode, predictor
        self.topk, self.max_pages = topk, max_pages
        self.on_predict, self.trace = on_predict, trace
        self.counts = {t:Counter() for t in layers}

    def predict(self, source, row, h, prev, layers, read_hc):
        target = self.sources[source]
        pos = prev.get('length', 0)
        # The dense path has no sparse selection. Never predict an unsealed group.
        if len(h)!=1 or (pos+1)//4<=512:
            return None
        started = perf_counter_ns()
        state = prev[target]
        available = pos//4
        n = min(self.topk, available)
        provider = self.predictor
        if isinstance(provider, str) and provider=='recent':
            values = range(available-1, available-1-n, -1)
        else:
            keys = torch.cat(state['keys'])
            if len(keys)!=available:
                raise ValueError('incomplete historical index')
            if callable(provider):
                # Extensions own their inputs and cannot edit the committed state.
                values = provider(IndexInput(source, target, pos, h.clone(), keys, n))
            else:
                query = IndexInput(source, target, pos, h, keys, n)
                values = project(query, layers[target][0], read_hc)
        groups = checked_groups(values, n, available)
        issued = perf_counter_ns()
        if self.on_predict:
            self.on_predict(row=row, source=source, target=target, position=pos, groups=groups)
        pages = state['kv']
        staging = None
        if self.mode=='prefetch' and isinstance(pages[0], Page):
            staging = pages[0].pager.stage(pages, groups, self.max_pages)
        return Forecast(self, row, source, target, pos, groups, staging, issued, issued-started)

    def summary(self):
        def scores(c):
            return dict(c, queries=c['queries'], hits=c['hits'], selected=c['selected'],
                        predicted=c['predicted'], exact_sets=c['exact_sets'], newly_sealed=c['newly_sealed'],
                        mean_prediction_ms=c['prediction_ns']/1e6/c['queries'] if c['queries'] else None,
                        mean_lead_ms=c['lead_ns']/1e6/c['queries'] if c['queries'] else None,
                        recall=c['hits']/c['selected'] if c['selected'] else None,
                        precision=c['hits']/c['predicted'] if c['predicted'] else None)
        return dict(distance=self.distance, mode=self.mode, topk=self.topk, max_pages=self.max_pages,
                    predictor=self.predictor if isinstance(self.predictor, str) else 'custom',
                    total=scores(sum(self.counts.values(), Counter())),
                    layers={k:scores(v) for k, v in self.counts.items()})


@dataclass
class Forecast:
    owner: Lookahead
    row: int
    source: int
    target: int
    position: int
    groups: tuple
    staging: object
    issued: int
    prediction_ns: int

    def observe(self, actual):
        truth = actual[0].tolist()
        # Host-visible IDs at each end. Includes intervening work and host stalls.
        lead = perf_counter_ns()-self.issued
        hits = len(set(self.groups).intersection(truth))
        c = self.owner.counts[self.target]
        c.update(queries=1, lead_ns=lead, prediction_ns=self.prediction_ns,
                 selected=len(truth), predicted=len(self.groups),
                 hits=hits, exact_sets=int(hits==len(self.groups)==len(truth)),
                 newly_sealed=sum(g>=self.position//4 for g in truth))
        if self.owner.trace:
            self.owner.trace(dict(row=self.row, source=self.source, target=self.target,
                                  position=self.position, lead_ns=lead, prediction_ns=self.prediction_ns,
                                  predicted=list(self.groups), actual=truth))

    def close(self):
        if self.staging is not None:
            self.staging.close()
            self.staging = None


def add_options(parser, *, paged):
    group = parser.add_argument_group('experimental early QSA indices')
    group.add_argument('--kv-lookahead', type=int, default=0, metavar='N',
                       help='lead in trunk layers, 0 disables prediction')
    group.add_argument('--kv-predictor', choices=('project', 'recent'), default='project')
    group.add_argument('--kv-targets', help='comma-separated zero-based QSA layer IDs')
    group.add_argument('--kv-lookahead-topk', type=int, default=512)
    group.add_argument('--kv-index-trace', metavar='FILE', help='create a new per-query JSONL trace')
    if paged:
        group.add_argument('--kv-lookahead-mode', choices=('shadow', 'prefetch'), default='shadow')
        group.add_argument('--kv-prefetch-pages', type=int, default=4)


def from_options(parser, args, stack):
    mode = getattr(args, 'kv_lookahead_mode', 'shadow')
    pages = getattr(args, 'kv_prefetch_pages', 4)
    if not args.kv_lookahead:
        if (mode!='shadow' or args.kv_targets is not None or args.kv_index_trace is not None
                or args.kv_predictor!='project' or args.kv_lookahead_topk!=512 or pages!=4):
            parser.error('supply a positive --kv-lookahead for index experiments')
        return None
    try:
        targets = None if args.kv_targets is None else [int(i) for i in args.kv_targets.split(',')]
        experiment = Lookahead(args.kv_lookahead, mode=mode, predictor=args.kv_predictor,
                               topk=args.kv_lookahead_topk, targets=targets, max_pages=pages)
        if args.kv_index_trace:
            stream = stack.enter_context(open(args.kv_index_trace, 'x', encoding='utf-8'))
            experiment.trace = lambda event: print(json.dumps(event), file=stream)
        return experiment
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
