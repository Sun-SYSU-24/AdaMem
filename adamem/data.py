import csv
import json
from pathlib import Path

import numpy as np
import torch


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def token(v):
    return isinstance(v, str) and bool(v.strip()) and v.strip() == v


def dump(v):
    return json.dumps(v, ensure_ascii=False, allow_nan=False)


def save(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def write_line(f, row):
    f.write(dump(row) + "\n")
    f.flush()


def load_rows(paths):
    for path in paths:
        with Path(path).open(encoding="utf-8-sig") as f:
            for j, line in enumerate(f, 1):
                r = json.loads(line)
                require(
                    isinstance(r, dict)
                    and token(r.get("sample_id"))
                    and isinstance(r.get("task"), str)
                    and r["task"].strip(),
                    f"Invalid record {path} line {j}",
                )
                yield r


def key(r):
    value = r.get("content_key", r["task"])
    require(isinstance(value, str) and value.strip(), "Missing content key")
    return " ".join(value.split())


def records(paths):
    data = {}
    seen, questions = set(), set()
    for r in load_rows(paths):
        i = r["sample_id"]
        require(i not in data, "Duplicate ID " + i)
        require(
            r.get("split") in ("bank", "train", "validation", "test"), "Invalid split"
        )
        q = " ".join(r["task"].split())
        require(key(r) not in seen and q not in questions, "Repeated task " + i)
        if r["split"] == "bank":
            require(
                isinstance(r.get("response"), str) and r["response"].strip(),
                "Missing bank response",
            )
        seen.add(key(r))
        questions.add(q)
        data[i] = r
    require(data, "No data")
    return data


def write_manifest(path, data):
    with path.open("x", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(("sample_id", "split"))
        w.writerows((i, r["split"]) for i, r in data.items())


def embeddings(paths, data):
    rows = {}
    dim = None
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            names = f["ids"].tolist()
            mat = np.asarray(f["features"], dtype=np.float32)
        require(
            isinstance(names, list)
            and mat.ndim == 2
            and len(names) == len(mat)
            and names,
            "Invalid feature matrix",
        )
        if dim is None:
            dim = mat.shape[1]
        require(mat.shape[1] == dim and dim > 0, "Feature dimensions differ")
        norm = np.linalg.norm(mat, axis=1, keepdims=True)
        require(
            np.isfinite(norm).all() and (norm > 1e-10).all(),
            "Need finite nonzero embeddings",
        )
        for i, v in zip(names, mat / norm, strict=True):
            require(token(i) and i not in rows, "Invalid or repeated feature ID")
            rows[i] = torch.from_numpy(v)
    require(rows.keys() == data.keys(), "Input and feature IDs differ")
    return rows


class Retrieval:
    def __init__(self, data, features, cfg):
        import faiss

        self.ids = [i for i, r in data.items() if r["split"] == "bank"]
        require(self.ids, "Missing bank")
        self.h = torch.stack([features[i] for i in self.ids])
        self.features = features
        mode = cfg["retrieval"]
        self.n = len(self.ids) if mode == "full" else cfg["pool_size"]
        require(
            1 <= cfg["grpo"]["max_items"] <= self.n <= len(self.ids),
            "Check selection size and bank size",
        )
        self.idx = None
        if mode == "full":
            return
        if mode == "exact":
            self.idx = faiss.IndexFlatIP(self.h.shape[1])
        elif mode == "hnsw":
            faiss.omp_set_num_threads(1)
            self.idx = faiss.IndexHNSWFlat(
                self.h.shape[1], 32, faiss.METRIC_INNER_PRODUCT
            )
            self.idx.hnsw.efConstruction = 128
            self.idx.hnsw.efSearch = max(128, 2 * self.n)
        else:
            raise ValueError("Invalid retrieval mode")
        self.idx.add(self.h.numpy())

    def fetch(self, keys, device):
        require(not set(keys).intersection(self.ids), "Bank used as query")
        query = torch.stack([self.features[i] for i in keys])
        if self.idx is None:
            indices = torch.arange(len(self.ids)).expand(len(keys), -1)
        else:
            mat = self.idx.search(query.numpy(), self.n)[1]
            require((mat >= 0).all(), "Incomplete retrieval")
            indices = torch.from_numpy(mat)
        mapping = [[self.ids[i] for i in row] for row in indices.tolist()]
        require(all(len(set(row)) == self.n for row in mapping), "Duplicate neighbors")
        return (query.to(device), self.h[indices].to(device)), mapping
