"""Batch-scoped cache for only ControlNet's timestep-independent image encoder."""
import torch


class ConditionEmbeddingCache:
    def __init__(self,module):
        self.module=module
        self.original_forward=None
        self.weights=None
        self.input=None
        self.snapshot=None
        self.output=None
        self.native_calls=0
        self.hits=0
        self.invalidations=0

    def __enter__(self):
        if self.module.training:
            raise RuntimeError('Condition cache requires eval mode')
        self.original_forward=self.module.forward
        self.weights=tuple(p._version for p in self.module.parameters())
        self.module.forward=self.forward
        return self

    def forward(self,conditioning):
        if torch.is_grad_enabled():
            raise RuntimeError('Condition cache is inference-only')
        if tuple(p._version for p in self.module.parameters())!=self.weights:
            raise RuntimeError('Encoder parameters changed inside a cache scope')
        # Explicit value comparison also detects in-place changes to inference tensors,
        # which do not have normal Tensor version counters. Include its cost in timings.
        reuse=(self.output is not None and conditioning is self.input
            and conditioning.shape==self.snapshot.shape and conditioning.dtype==self.snapshot.dtype
            and conditioning.device==self.snapshot.device and torch.equal(conditioning,self.snapshot))
        if reuse:
            self.hits+=1
            return self.output
        if self.output is not None:self.invalidations+=1
        self.output=None;self.snapshot=None;self.input=None
        result=self.original_forward(conditioning)
        self.native_calls+=1
        self.input=conditioning
        self.snapshot=conditioning.detach().clone()
        self.output=result
        return result

    def __exit__(self,kind,value,tb):
        self.module.forward=self.original_forward
        self.input=None;self.snapshot=None;self.output=None
        return False
