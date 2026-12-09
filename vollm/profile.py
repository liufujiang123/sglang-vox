"""Measured latency surfaces. Unknown or extrapolated work is never priced at zero."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from itertools import product
from functools import lru_cache
from pathlib import Path
import json, math, statistics, time

class OutsideProfile(ValueError): pass

@dataclass(frozen=True)
class Sample:
    coordinates: tuple[int, ...]
    wall_ms: tuple[float, ...]
    gpu_ms: tuple[float, ...] = ()
    @property
    def upper_ms(self): return max(self.wall_ms)

class LatencySurface:
    def __init__(self, samples: list[Sample]):
        if not samples: raise ValueError('empty latency profile')
        self.samples = samples
        self.rank = len(samples[0].coordinates)
        for s in samples:
            if len(s.coordinates) != self.rank or not s.wall_ms or not all(math.isfinite(v) and v > 0 for v in s.wall_ms):
                raise ValueError('invalid measured latency')
        self.upper={s.coordinates:max(t.upper_ms for t in samples if all(a<=b for a,b in zip(t.coordinates,s.coordinates))) for s in samples}
    @lru_cache(maxsize=32768)
    def estimate(self, *coordinates: int) -> float:
        if len(coordinates)!=self.rank: raise ValueError('profile rank mismatch')
        candidates=[s for s in self.samples if all(a>=b for a,b in zip(s.coordinates,coordinates))]
        if not candidates: raise OutsideProfile(f'no measured dominating point for {coordinates}')
        # Minimum over dominating upper envelopes is monotone: increasing work
        # only removes candidates. A nearest-neighbor choice lacks this property.
        return min(self.upper[s.coordinates] for s in candidates)
    def dump(self, path: str|Path, metadata: dict):
        Path(path).write_text(json.dumps({'metadata':metadata,'samples':[asdict(s) for s in self.samples]},indent=2))
    @classmethod
    def load(cls,path):
        d=json.loads(Path(path).read_text())
        return cls([Sample(tuple(s['coordinates']),tuple(s['wall_ms']),tuple(s.get('gpu_ms',()))) for s in d['samples']])

def measure_cuda(call, *, warmup=5, repeats=20) -> tuple[tuple[float,...],tuple[float,...]]:
    import torch
    if repeats<1 or warmup<0: raise ValueError('invalid profiling counts')
    with torch.inference_mode():
        for _ in range(warmup): call()
        torch.cuda.synchronize()
        wall=[]; gpu=[]
        for _ in range(repeats):
            a=torch.cuda.Event(enable_timing=True); b=torch.cuda.Event(enable_timing=True)
            start=time.perf_counter_ns(); a.record(); call(); b.record(); b.synchronize()
            wall.append((time.perf_counter_ns()-start)/1e6); gpu.append(a.elapsed_time(b))
    return tuple(wall),tuple(gpu)

def bounded_zigzag(axes: tuple[list[int],list[int]], measure, threshold_ms: float):
    """Paper-inspired 2D boundary search; assumes monotone cost at the boundary.

    Records crossing points and reports skipped points, which require independent
    holdout validation. An OOM propagates rather than masquerading as a latency.
    """
    batches,lengths=axes
    if batches!=sorted(set(batches)) or lengths!=sorted(set(lengths)) or not batches or not lengths:
        raise ValueError('axes must be nonempty, unique, increasing')
    upper=len(lengths)-1; samples=[]; skipped=[]
    for row,batch in enumerate(batches):
        order=list(range(upper+1))
        if row%2: order.reverse()
        row_limit=upper
        for col in order:
            if col>row_limit:
                skipped.append((batch,lengths[col])); continue
            s=measure((batch,lengths[col])); samples.append(s)
            if s.upper_ms>threshold_ms:
                row_limit=min(row_limit,col-1)
        skipped.extend((batch,l) for l in lengths[upper+1:])
        upper=min(upper,row_limit)
        if upper<0:
            for remaining in batches[row+1:]: skipped.extend((remaining,l) for l in lengths)
            break
    return samples,skipped
