import math

import torch
from torch import nn


class Pointer(nn.Module):
    def __init__(
        self,
        dim,
        heads=8,
        ff=None,
        temperature=1.0,
        top_p=0.95,
        encoder=True,
        sequential=True,
    ):
        super().__init__()
        if (
            dim < 1
            or heads < 1
            or dim % heads
            or not 0 < top_p <= 1
            or not 0 < temperature < math.inf
        ):
            raise ValueError("Bad Transformer or sampling configuration")
        ff = 4 * dim if ff is None else ff
        self.model_config = {
            "dim": dim,
            "heads": heads,
            "ff": ff,
            "temperature": temperature,
            "top_p": top_p,
            "encoder": encoder,
            "sequential": sequential,
        }
        self.sequential = sequential
        self.temperature = temperature
        self.top_p = top_p
        kw = {
            "d_model": dim,
            "nhead": heads,
            "dim_feedforward": ff,
            "dropout": 0.0,
            "activation": "gelu",
            "batch_first": True,
        }
        self.encoder = nn.TransformerEncoderLayer(**kw) if encoder else nn.Identity()
        self.decoder = nn.TransformerDecoderLayer(**kw)
        self.bos = nn.Parameter(torch.empty(dim))
        nn.init.normal_(self.bos, std=dim**-0.5)
        self.pointer = nn.Linear(dim, dim, bias=False)
        nn.init.xavier_uniform_(self.pointer.weight, gain=dim**-0.5)

    def encode(self, query, pool):
        return self.encoder(torch.cat((query[:, None, :], pool), dim=1))

    def logits(self, hidden, prefix):
        b, total, d = hidden.shape
        n = total - 1
        t = prefix.size(1) + 1
        if (
            prefix.shape[0] != b
            or t > n
            or ((prefix < 0) | (prefix >= n)).any()
            or (torch.diff(prefix.sort(-1).values, dim=1) == 0).any()
        ):
            raise ValueError("Invalid prefix")
        candidates = hidden[:, 1:]
        device = hidden.device
        rows = torch.arange(b, device=device)[:, None]
        tokens = torch.cat((self.bos.expand(b, 1, d), candidates[rows, prefix]), dim=1)
        j = torch.arange(d, device=device)
        ang = torch.arange(t, dtype=tokens.dtype, device=device)[:, None] * torch.exp(
            -math.log(10000.0) * 2 * (j // 2).to(tokens.dtype) / d
        )
        tokens = tokens + torch.where(j % 2 == 0, ang.sin(), ang.cos())
        causal = torch.triu(
            torch.ones(t, t, dtype=torch.bool, device=device), diagonal=1
        )
        out = self.decoder(tokens, hidden, tgt_mask=causal)
        scores = self.pointer(out) @ candidates.transpose(-1, -2)
        if not self.sequential:
            scores = scores[:, :1].expand(-1, t, -1)
        mask = torch.zeros(b, t, n, dtype=torch.bool, device=device)
        mask[rows, torch.arange(1, t, device=device), prefix] = True
        legal = mask.cumsum(1) == 0
        return scores, legal

    @torch.no_grad()
    def greedy(self, query, pool, k=4):
        hidden = self.encode(query, pool)
        if not 0 < k <= pool.shape[1]:
            raise ValueError("Invalid number of selections")
        ids = torch.empty((len(query), 0), dtype=torch.long, device=query.device)
        for _ in range(k):
            z, mask = self.logits(hidden, ids)
            chosen = z[:, -1].masked_fill(~mask[:, -1], -torch.inf).argmax(-1)
            ids = torch.cat((ids, chosen[:, None]), 1)
        return ids
