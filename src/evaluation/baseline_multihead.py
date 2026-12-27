"""Structured MLP baseline with family + subtype + direction heads.

This three-head variant is distinct from the four-head baseline in baseline_multihead_ths.py.

Run (matches the paper's 5,000-pair stratified slice per split):
    python -m src.evaluation.baseline_multihead --split pair_cold \\
      --manifest_jsonl outputs/eval_prompts/pair_cold_test_5000_stratified.manifest.jsonl \\
      --run_name multihead_pair_cold_5K --epochs 8
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import f1_score

from src.evaluation.baseline_xgboost import (
    ROOT, DATA, SPLITS_DIR, AUDIT_DIR, SCALAR_FEATURES,
    build_drug_fp_sparse,
)

DIRECTIONS = ["a_to_b", "b_to_a", "bidirectional", "n/a"]
DIR2IDX = {d: i for i, d in enumerate(DIRECTIONS)}


def _direction_tag(row: dict) -> str:
    """Canonical direction relative to the pair's (a_id, b_id) ordering."""
    if row.get("bidirectional"):
        return "bidirectional"
    s, o = row.get("subject_drugbank_id"), row.get("object_drugbank_id")
    a, b = row["a_id"], row["b_id"]
    if s == a and o == b:
        return "a_to_b"
    if s == b and o == a:
        return "b_to_a"
    return "n/a"


def _pair_scalars(pairs, sig_index):
    scalars = np.zeros((len(pairs), len(SCALAR_FEATURES)), dtype=np.float32)
    for i, p in enumerate(pairs):
        sig = sig_index.get(p["pair_id"])
        if not sig:
            continue
        for j, feat in enumerate(SCALAR_FEATURES):
            v = sig.get(feat)
            if v is not None:
                scalars[i, j] = float(v)
    mu = scalars.mean(axis=0, keepdims=True)
    sd = scalars.std(axis=0, keepdims=True) + 1e-6
    return (scalars - mu) / sd


def _macro_f1(y_true, y_pred):
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True,
                    choices=["random_full", "drug_cold", "pair_cold"])
    ap.add_argument("--manifest_jsonl", default=None,
                    help="Restrict test eval to these pair_ids (train stays full).")
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=1024)
    args = ap.parse_args()

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Labels: family + subtype + direction ────────────────────────────────
    print("[mh] loading labels ...", flush=True)
    labels = pq.read_table(
        DATA / "labels_hierarchical.parquet",
        columns=["pair_id", "a_id", "b_id", "family", "subtype",
                 "subject_drugbank_id", "object_drugbank_id", "bidirectional"],
    ).to_pylist()
    truth = {r["pair_id"]: r for r in labels}

    families = sorted({r["family"] for r in labels})
    subtypes = sorted({r["subtype"] for r in labels})
    fam2idx = {f: i for i, f in enumerate(families)}
    sub2idx = {s: i for i, s in enumerate(subtypes)}
    print(f"[mh] {len(fam2idx)} families, {len(sub2idx)} subtypes, "
          f"{len(DIRECTIONS)} directions", flush=True)

    # ── Pairs + signatures ───────────────────────────────────────────────────
    pairs_rows = pq.read_table(DATA / "pairs.parquet",
                               columns=["pair_id", "a_id", "b_id"]).to_pylist()
    pair_index = {r["pair_id"]: r for r in pairs_rows}
    sig_rows = pq.read_table(DATA / "pair_signatures.parquet",
                             columns=["pair_id"] + SCALAR_FEATURES).to_pylist()
    sig_index = {r["pair_id"]: r for r in sig_rows}

    # ── Split partitions ─────────────────────────────────────────────────────
    manifest = pq.read_table(SPLITS_DIR / f"manifest_{args.split}.parquet").to_pylist()
    train_pids = [r["pair_id"] for r in manifest if r["split"] == "train"]
    test_pids = [r["pair_id"] for r in manifest if r["split"] == "test"]
    if args.manifest_jsonl:
        subset = set()
        with open(args.manifest_jsonl) as f:
            for line in f:
                if line.strip():
                    subset.add(json.loads(line)["pair_id"])
        before = len(test_pids)
        test_pids = [p for p in test_pids if p in subset]
        print(f"[mh] manifest filter test: {before:,} -> {len(test_pids):,}", flush=True)

    # keep only pids present in labels + pair_index + sig_index
    def _ok(p):
        return p in truth and p in pair_index
    train_pids = [p for p in train_pids if _ok(p)]
    test_pids = [p for p in test_pids if _ok(p)]
    print(f"[mh] train={len(train_pids):,} test={len(test_pids):,}", flush=True)

    def _targets(pids):
        yf = np.fromiter((fam2idx[truth[p]["family"]] for p in pids),
                         dtype=np.int64, count=len(pids))
        ys = np.fromiter((sub2idx[truth[p]["subtype"]] for p in pids),
                         dtype=np.int64, count=len(pids))
        yd = np.fromiter((DIR2IDX[_direction_tag(truth[p])] for p in pids),
                         dtype=np.int64, count=len(pids))
        return yf, ys, yd

    yf_tr, ys_tr, yd_tr = _targets(train_pids)
    yf_te, ys_te, yd_te = _targets(test_pids)

    # ── Features ─────────────────────────────────────────────────────────────
    print("[mh] building Morgan FP matrix ...", flush=True)
    fp_matrix, id_to_idx = build_drug_fp_sparse()
    fp_dense = fp_matrix.toarray().astype(np.float32)
    sentinel = np.zeros((1, fp_dense.shape[1]), dtype=np.float32)
    fp_dense = np.vstack([fp_dense, sentinel])
    sentinel_idx = fp_dense.shape[0] - 1

    def pair_arrays(pids):
        pairs = [pair_index[p] for p in pids]
        a = np.fromiter((id_to_idx.get(p["a_id"], sentinel_idx) for p in pairs),
                        dtype=np.int64, count=len(pairs))
        b = np.fromiter((id_to_idx.get(p["b_id"], sentinel_idx) for p in pairs),
                        dtype=np.int64, count=len(pairs))
        s = _pair_scalars(pairs, sig_index)
        return a, b, s

    tr_a, tr_b, tr_s = pair_arrays(train_pids)
    te_a, te_b, te_s = pair_arrays(test_pids)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"[mh] device={device}", flush=True)

    class MultiHeadPairMLP(nn.Module):
        def __init__(self, fp_dim, scalar_dim, n_fam, n_sub, n_dir, hidden):
            super().__init__()
            self.trunk = nn.Sequential(
                nn.Linear(4 * fp_dim + scalar_dim, hidden), nn.ReLU(), nn.Dropout(0.25),
                nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(0.25),
            )
            self.head_fam = nn.Linear(hidden // 2, n_fam)
            self.head_sub = nn.Linear(hidden // 2, n_sub)
            self.head_dir = nn.Linear(hidden // 2, n_dir)

        def forward(self, xa, xb, scalars):
            z = torch.cat([xa, xb, torch.abs(xa - xb), xa * xb, scalars], dim=-1)
            h = self.trunk(z)
            return self.head_fam(h), self.head_sub(h), self.head_dir(h)

    fp_t = torch.tensor(fp_dense, dtype=torch.float32, device=device)
    model = MultiHeadPairMLP(fp_t.shape[1], len(SCALAR_FEATURES),
                             len(fam2idx), len(sub2idx), len(DIRECTIONS),
                             args.hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    def class_weights(y, n):
        counts = np.bincount(y, minlength=n).astype(np.float32)
        w = counts.sum() / np.maximum(counts, 1.0)
        return torch.tensor(w / w.mean(), dtype=torch.float32, device=device)

    wf = class_weights(yf_tr, len(fam2idx))
    ws = class_weights(ys_tr, len(sub2idx))
    wd = class_weights(yd_tr, len(DIRECTIONS))

    yf_t = torch.tensor(yf_tr, device=device)
    ys_t = torch.tensor(ys_tr, device=device)
    yd_t = torch.tensor(yd_tr, device=device)
    tr_s_t = torch.tensor(tr_s, dtype=torch.float32, device=device)

    n = len(train_pids)
    rng = np.random.default_rng(1)
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(n)
        losses = []
        for st in range(0, n, args.batch_size):
            idx = order[st: st + args.batch_size]
            a = torch.tensor(tr_a[idx], dtype=torch.long, device=device)
            b = torch.tensor(tr_b[idx], dtype=torch.long, device=device)
            lf, ls, ld = model(fp_t[a], fp_t[b], tr_s_t[idx])
            loss = (F.cross_entropy(lf, yf_t[idx], weight=wf)
                    + F.cross_entropy(ls, ys_t[idx], weight=ws)
                    + F.cross_entropy(ld, yd_t[idx], weight=wd))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        print(f"[mh] epoch {ep}/{args.epochs} loss={np.mean(losses):.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)

    # ── Eval ─────────────────────────────────────────────────────────────────
    model.eval()
    pf, ps, pd = [], [], []
    te_s_t = torch.tensor(te_s, dtype=torch.float32, device=device)
    with torch.no_grad():
        for st in range(0, len(test_pids), args.batch_size):
            sl = slice(st, min(st + args.batch_size, len(test_pids)))
            a = torch.tensor(te_a[sl], dtype=torch.long, device=device)
            b = torch.tensor(te_b[sl], dtype=torch.long, device=device)
            lf, ls, ld = model(fp_t[a], fp_t[b], te_s_t[sl])
            pf.append(lf.argmax(-1).cpu().numpy())
            ps.append(ls.argmax(-1).cpu().numpy())
            pd.append(ld.argmax(-1).cpu().numpy())
    pf, ps, pd = np.concatenate(pf), np.concatenate(ps), np.concatenate(pd)

    res = {
        "split": args.split,
        "run_name": args.run_name,
        "test_size": len(test_pids),
        "train_size": len(train_pids),
        "epochs": args.epochs,
        "n_families": len(fam2idx), "n_subtypes": len(sub2idx),
        "family_macro_f1": _macro_f1(yf_te, pf),
        "subtype_macro_f1": _macro_f1(ys_te, ps),
        "direction_macro_f1": _macro_f1(yd_te, pd),
        "family_acc": float((yf_te == pf).mean()),
        "subtype_acc": float((ys_te == ps).mean()),
        "direction_acc": float((yd_te == pd).mean()),
        "direction_dist_true": {DIRECTIONS[i]: int((yd_te == i).sum()) for i in range(len(DIRECTIONS))},
        "train_time_sec": time.time() - t0,
    }
    out = AUDIT_DIR / f"multihead_{args.run_name}.json"
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    print(f"[mh] wrote {out}")


if __name__ == "__main__":
    main()
