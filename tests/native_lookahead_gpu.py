"""Optional real, mixed-batch verification for a custom index provider on ROCm."""
import os
import torch
from rcptc_native.lookahead import Lookahead
from rcptc_native.model import Qwen4
from rcptc_native.numerics import uniform


def main():
    uniform.set(True)
    model = Qwen4(os.environ['MODEL'])
    history = model.step({}, [3177, 369, 11751, 13]*640)
    work = [(history, [6830], True), (history, [198], True), (history, [727, 884], True)]
    control = model.batch(work)
    targets = (3, 7, 39)
    events = []
    def custom(q):
        assert q.position==2560 and q.keys.shape==(640, 128)
        assert q.hidden.shape==(1, 4, 2048)
        q.keys.zero_()
        q.hidden.zero_()
        return range(q.count)
    model.lookahead = Lookahead(2, predictor=custom, targets=targets, topk=16,
                                on_predict=lambda **e:events.append(('early', e['source'], e['row'])),
                                trace=lambda e:events.append(('actual', e['target'], e['row'])))
    result = model.batch(work, trace=lambda layer, *_:events.append(('end', layer)))
    for ref, out in zip(control, result, strict=True):
        assert torch.equal(ref['logits'], out['logits'])
    assert model.lookahead.summary()['total']['queries']==len(targets)*2
    for t in targets:
        for row in range(2):
            assert (events.index(('early', t-2, row)) < events.index(('end', t-2)) <
                    events.index(('end', t-1)) < events.index(('actual', t, row)))
    assert ('early', 1, 2) not in events
    print('Lookahead callbacks preceded both layers. Mixed batch logits match with custom provider.')


if __name__=='__main__':
    main()
