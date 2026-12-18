import numpy as np
import torch

if __package__:
    from .extra_utils import res_to_list, res_to_seq
else:
    from extra_utils import res_to_list, res_to_seq


class AbRestore:
    def __init__(self, spread=11, device='cpu', ncpu=1):
        self.spread = spread
        self.device = device
        self.ncpu = ncpu

    def _initiate_abrestore(self, model, tokenizer):
        self.AbLang = model
        self.tokenizer = tokenizer

    def restore(self, seqs, align=False, **kwargs):
        """Return input unchanged. The model adapter overrides this base method."""
        return seqs
