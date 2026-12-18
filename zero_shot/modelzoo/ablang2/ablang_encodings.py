"""Base interface implemented by the paired AbLang2 adapter."""


class AbEncoding:
    def __init__(self, device='cpu', ncpu=1):
        self.device = device
        self.ncpu = ncpu

    def _initiate_abencoding(self, model, tokenizer):
        self.AbLang = model
        self.tokenizer = tokenizer

    def _encode_sequences(self, seqs):
        # This will be overridden by the adapter
        pass

    def seqcoding(self, seqs, **kwargs):
        """Sequence specific representations"""
        pass

    def rescoding(self, seqs, align=False, **kwargs):
        """Residue specific representations."""
        pass

    def likelihood(self, seqs, align=False, stepwise_masking=False, **kwargs):
        """Likelihood of mutations"""
        pass

    def probability(self, seqs, align=False, stepwise_masking=False, **kwargs):
        """Probability of mutations"""
        pass
