import argparse
from pathlib import Path

import numpy as np
import torch

from adamem.data import records, require


@torch.inference_mode()
def encode(args):
    from transformers import AutoModel, AutoTokenizer

    require(
        min(args.batch, args.max_length) > 0, "Batch size and length must be positive"
    )
    data = records([args.input])
    tok = AutoTokenizer.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=False
    )
    model = (
        AutoModel.from_pretrained(
            args.model,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
        )
        .to(args.device)
        .eval()
    )
    ids = list(data)
    features = []
    for j in range(0, len(ids), args.batch):
        rows = [data[k] for k in ids[j : j + args.batch]]
        texts = [
            r["task"] + ("\n" + r["response"] if r["split"] == "bank" else "")
            for r in rows
        ]
        inputs = tok(
            texts,
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        ).to(args.device)
        states = model(**inputs).last_hidden_state.float()
        if args.pooling == "cls":
            h = states[:, 0, :]
        else:
            mask = inputs["attention_mask"].unsqueeze(-1).float()
            h = (states * mask).sum(1) / mask.sum(1).clamp_min(1)
        features.append(torch.nn.functional.normalize(h, dim=1).cpu().numpy())
    with args.output.open("xb") as f:
        np.savez(f, ids=np.asarray(ids), features=np.concatenate(features))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("input", "output", "model"):
        p.add_argument("--" + k, required=True, type=Path)
    p.add_argument("--pooling", choices=["cls", "mean"], default="cls")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--max-length", type=int, required=True)
    p.add_argument("--device", default="cpu")
    encode(p.parse_args())
