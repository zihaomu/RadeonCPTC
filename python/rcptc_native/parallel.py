"""Single-process two-rank tensor parallelism for the routed expert banks."""
import torch


class ExpertGroup:
    def __init__(self, devices, transport, layout='input'):
        if layout not in ('input', 'output') or (layout=='output' and len(devices)!=2):
            raise ValueError('output partition requires two devices')
        self.layout = layout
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
        self.overlap = False

    def copy(self, x, target):
        if x.device==target:
            return x
        if self.path=='host':
            return x.cpu().to(target)
        # PyTorch issues cross-device HIP copies and establishes stream dependencies.
        return x.to(target, non_blocking=True)

    def output_partition(self, x, ids, order, ends, shards):
        # Gather the 2x256 Gate/Up channels before Down. No rounded K partials.
        inputs, halves, rows = [], [], []

        def stage(d):
            with torch.cuda.device(d):
                return self.copy(x,d), self.copy(order,d), self.copy(ends,d)

        # Each peer copy introduces a stream dependency. In overlap mode submit
        # both exchanges before launching the projections that depend on them.
        if self.overlap:
            inputs = [stage(d) for d in self.devices]
        for i, (d,part) in enumerate(zip(self.devices,shards)):
            with torch.cuda.device(d):
                if not self.overlap:
                    inputs.append(stage(d))
                halves.append(part.gate_shard(*inputs[i]))

        def gather(d):
            with torch.cuda.device(d):
                return torch.cat([self.copy(h, d) for h in halves], dim=2).flatten(1)

        both = [gather(d) for d in self.devices] if self.overlap else None
        for i, (d,part) in enumerate(zip(self.devices,shards)):
            with torch.cuda.device(d):
                full = both[i] if both is not None else gather(d)
                rows.append(part.project(full, inputs[i][2], True))
        result = torch.cat([self.copy(y, self.devices[0]) for y in rows], dim=1)
        if shards[0].protected:
            shards[0].apply_protected(result,x[order//8].contiguous(),ids,order)
        return result.float()

    def reduce(self, x, ids, order, ends, shards):
        if [s.device for s in shards]!=self.devices:
            raise ValueError('incomplete expert ranks')
        if self.layout=='output':
            return self.output_partition(x, ids, order, ends, shards)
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
