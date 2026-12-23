"""Single-process two-rank tensor parallelism for the routed expert banks."""
import torch


class ExpertGroup:
    def __init__(self, devices, transport):
        self.devices = devices
        if transport not in ('auto', 'host', 'peer'):
            raise ValueError('unknown transport')
        self.links = []
        if len(devices)==2:
            self.links = [torch.cuda.can_device_access_peer(a, b)
                          for a, b in ((0, 1), (1, 0))]
            if transport=='peer' and not all(self.links):
                raise RuntimeError('bidirectional peer access unavailable')
        self.path = ('local' if len(devices)==1 else
                     'host' if transport=='host' or not all(self.links) else 'peer')
        self.completed = 0

    def copy(self, x, target):
        if x.device==target:
            return x
        if self.path=='host':
            return x.cpu().to(target)
        # PyTorch issues cross-device HIP copies and establishes stream dependencies.
        return x.to(target, non_blocking=True)

    def reduce(self, x, ids, order, ends, shards):
        if [s.device for s in shards]!=self.devices:
            raise ValueError('incomplete expert ranks')
        results = []
        for d, part in zip(self.devices, shards):
            with torch.cuda.device(d):
                args = [self.copy(t, d) for t in (x, ids, order, ends)]
                y = part(*args)
                if y.device!=d or y.shape!=(len(order), 2048):
                    raise RuntimeError('incomplete local projection')
                results.append(y)
        out = results[0].float()
        if len(results)==2:
            out += self.copy(results[1], self.devices[0]).float()
        return out

    def barrier(self):
        # No state is published to the scheduler until all participating devices finish.
        for device in self.devices:
            torch.cuda.synchronize(device)
        self.completed += 1
