"""Four-head structural baseline. Use the prediction dump to score exact family, subtype and direction. The optional weighted score below is a separate diagnostic.

THS weights match `src/evaluation/ths_score.py` exactly:
    family 0.40 + subtype 0.30 + direction 0.15 + polarity 0.15
Direction is scored coarsely there ("bidirectional" vs "directed"), so we map the
4-way head down before scoring, exactly as `_norm_dir` does for MADE.

Run (all three splits, ~2 min each on MPS/CUDA):

    for SP in random_full drug_cold pair_cold; do
      python -m src.evaluation.baseline_multihead_ths --split $SP \
        --manifest_jsonl outputs/eval_prompts/${SP}_test_5000_stratified.manifest.jsonl \
        --run_name mh_ths_${SP} --epochs 8
    done

Writes:
    outputs/baselines_perpair/preds_multihead_{split}.jsonl   (per-pair, ab order)
    outputs/audit/multihead_ths_{run_name}.json               (THS + per-tier acc)
"""
from __future__ import annotations

import argparse
import json
import time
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

# Sorted for a stable index; "none" stands in for a null polarity so the head
# always has a defined target.
POLARITIES = ["down", "none", "risk", "risk_down", "up"]
POL2IDX = {p: i for i, p in enumerate(POLARITIES)}

# Must match src/evaluation/ths_score.py
W_THS = {"family": 0.40, "subtype": 0.30, "direction": 0.15, "polarity": 0.15}


def _direction_tag(row: dict) -> str:
    if row.get("bidirectional"):
        return "bidirectional"
    s, o = row.get("subject_drugbank_id"), row.get("object_drugbank_id")
    a, b = row["a_id"], row["b_id"]
    if s == a and o == b:
        return "a_to_b"
    if s == b and o == a:
        return "b_to_a"
    return "n/a"


def _polarity_tag(row: dict) -> str:
    p = row.get("polarity")
    return p if p in POL2IDX else "none"


def _norm_dir(d: str) -> str:
    """Coarse direction, identical to ths_score._norm_dir."""
    if not d:
        return "none"
    d = str(d).lower()
    if "bidirect" in d:
        return "bidirectional"
    if d in {"a_to_b", "b_to_a", "directed"}:
        return "directed"
    return d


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
    ap.add_argument("--manifest_jsonl", default=None)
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
    pred_dir = ROOT / "outputs/baselines_perpair"
    pred_dir.mkdir(parents=True, exist_ok=True)

    print("[mh-ths] loading labels ...", flush=True)
    labels = pq.read_table(
        DATA / "labels_hierarchical.parquet",
        columns=["pair_id", "a_id", "b_id", "family", "subtype", "polarity",
                 "subject_drugbank_id", "object_drugbank_id", "bidirectional"],
    ).to_pylist()
    truth = {r["pair_id"]: r for r in labels}

    families = sorted({r["family"] for r in labels})
    subtypes = sorted({r["subtype"] for r in labels})
    fam2idx = {f: i for i, f in enumerate(families)}
    sub2idx = {s: i for i, s in enumerate(subtypes)}
    idx2fam = {i: f for f, i in fam2idx.items()}
    idx2sub = {i: s for s, i in sub2idx.items()}
    print(f"[mh-ths] {len(fam2idx)} families, {len(sub2idx)} subtypes, "
          f"{len(DIRECTIONS)} directions, {len(POLARITIES)} polarities", flush=True)

    pairs_rows = pq.read_table(DATA / "pairs.parquet",
                               columns=["pair_id", "a_id", "b_id"]).to_pylist()
    pair_index = {r["pair_id"]: r for r in pairs_rows}
    sig_rows = pq.read_table(DATA / "pair_signatures.parquet",
                             columns=["pair_id"] + SCALAR_FEATURES).to_pylist()
    sig_index = {r["pair_id"]: r for r in sig_rows}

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
        print(f"[mh-ths] manifest filter test: {before:,} -> {len(test_pids):,}", flush=True)

    def _ok(p):
        return p in truth and p in pair_index
    train_pids = [p for p in train_pids if _ok(p)]
    test_pids = [p for p in test_pids if _ok(p)]
    print(f"[mh-ths] train={len(train_pids):,} test={len(test_pids):,}", flush=True)

    def _targets(pids):
        yf = np.fromiter((fam2idx[truth[p]["family"]] for p in pids),
                         dtype=np.int64, count=len(pids))
        ys = np.fromiter((sub2idx[truth[p]["subtype"]] for p in pids),
                         dtype=np.int64, count=len(pids))
        yd = np.fromiter((DIR2IDX[_direction_tag(truth[p])] for p in pids),
                         dtype=np.int64, count=len(pids))
        yp = np.fromiter((POL2IDX[_polarity_tag(truth[p])] for p in pids),
                         dtype=np.int64, count=len(pids))
        return yf, ys, yd, yp

    yf_tr, ys_tr, yd_tr, yp_tr = _targets(train_pids)
    yf_te, ys_te, yd_te, yp_te = _targets(test_pids)

    print("[mh-ths] building Morgan FP matrix ...", flush=True)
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
    print(f"[mh-ths] device={device}", flush=True)

    class FourHeadPairMLP(nn.Module):
        def __init__(self, fp_dim, scalar_dim, n_fam, n_sub, n_dir, n_pol, hidden):
            super().__init__()
            self.trunk = nn.Sequential(
                nn.Linear(4 * fp_dim + scalar_dim, hidden), nn.ReLU(), nn.Dropout(0.25),
                nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(0.25),
            )
            self.head_fam = nn.Linear(hidden // 2, n_fam)
            self.head_sub = nn.Linear(hidden // 2, n_sub)
            self.head_dir = nn.Linear(hidden // 2, n_dir)
            self.head_pol = nn.Linear(hidden // 2, n_pol)

        def forward(self, xa, xb, scalars):
            z = torch.cat([xa, xb, torch.abs(xa - xb), xa * xb, scalars], dim=-1)
            h = self.trunk(z)
            return (self.head_fam(h), self.head_sub(h),
                    self.head_dir(h), self.head_pol(h))

    fp_t = torch.tensor(fp_dense, dtype=torch.float32, device=device)
    model = FourHeadPairMLP(fp_t.shape[1], len(SCALAR_FEATURES),
                            len(fam2idx), len(sub2idx), len(DIRECTIONS),
                            len(POLARITIES), args.hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    def class_weights(y, n):
        counts = np.bincount(y, minlength=n).astype(np.float32)
        w = counts.sum() / np.maximum(counts, 1.0)
        return torch.tensor(w / w.mean(), dtype=torch.float32, device=device)

    wf = class_weights(yf_tr, len(fam2idx))
    ws = class_weights(ys_tr, len(sub2idx))
    wd = class_weights(yd_tr, len(DIRECTIONS))
    wp = class_weights(yp_tr, len(POLARITIES))

    yf_t = torch.tensor(yf_tr, device=device)
    ys_t = torch.tensor(ys_tr, device=device)
    yd_t = torch.tensor(yd_tr, device=device)
    yp_t = torch.tensor(yp_tr, device=device)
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
            lf, ls, ld, lp = model(fp_t[a], fp_t[b], tr_s_t[idx])
            loss = (F.cross_entropy(lf, yf_t[idx], weight=wf)
                    + F.cross_entropy(ls, ys_t[idx], weight=ws)
                    + F.cross_entropy(ld, yd_t[idx], weight=wd)
                    + F.cross_entropy(lp, yp_t[idx], weight=wp))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        print(f"[mh-ths] epoch {ep}/{args.epochs} loss={np.mean(losses):.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)

    model.eval()
    te_s_t = torch.tensor(te_s, dtype=torch.float32, device=device)

    def predict(first, second):
        """Run the model with `first` named as drug A and `second` as drug B.

        The pair-level scalars are symmetric functions of the pair, so only the
        two fingerprint slots move; this is exactly the mirror operation applied
        to MADE, and it is what makes MFS/MPS comparable across the two systems.
        """
        F, S, D, P = [], [], [], []
        with torch.no_grad():
            for st in range(0, len(test_pids), args.batch_size):
                sl = slice(st, min(st + args.batch_size, len(test_pids)))
                x = torch.tensor(first[sl], dtype=torch.long, device=device)
                y = torch.tensor(second[sl], dtype=torch.long, device=device)
                lf, ls, ld, lp = model(fp_t[x], fp_t[y], te_s_t[sl])
                F.append(lf.argmax(-1).cpu().numpy())
                S.append(ls.argmax(-1).cpu().numpy())
                D.append(ld.argmax(-1).cpu().numpy())
                P.append(lp.argmax(-1).cpu().numpy())
        return (np.concatenate(F), np.concatenate(S),
                np.concatenate(D), np.concatenate(P))

    pf, ps, pd, pp = predict(te_a, te_b)            # AB ordering
    pf_ba, ps_ba, pd_ba, _ = predict(te_b, te_a)    # BA ordering (mirror)

    # ── Mirror stability, defined as for MADE (App. H) ──────────────────────
    # MFS: family prediction unchanged when the pair is reordered.
    mfs = float((pf == pf_ba).mean())
    # MPS: direction tag flips correctly, among pairs whose family is correct
    # in BOTH orderings. tau swaps a_to_b <-> b_to_a and fixes the rest.
    TAU = {DIR2IDX["a_to_b"]: DIR2IDX["b_to_a"],
           DIR2IDX["b_to_a"]: DIR2IDX["a_to_b"],
           DIR2IDX["bidirectional"]: DIR2IDX["bidirectional"],
           DIR2IDX["n/a"]: DIR2IDX["n/a"]}
    both_fam_ok = (pf == yf_te) & (pf_ba == yf_te)
    if both_fam_ok.sum():
        flipped = np.array([TAU[int(d)] for d in pd])
        mps = float((pd_ba[both_fam_ok] == flipped[both_fam_ok]).mean())
    else:
        mps = float("nan")
    # Subtype stability, reported for completeness.
    sub_stab = float((ps == ps_ba).mean())
    print(f"[mh-ths] MFS={mfs:.4f}  MPS={mps:.4f} (n={int(both_fam_ok.sum())})"
          f"  subtype-stable={sub_stab:.4f}", flush=True)

    # ── Per-pair dump in the shape ths_score.py expects ─────────────────────
    pred_path = pred_dir / f"preds_multihead_{args.split}.jsonl"
    with pred_path.open("w") as f:
        for i, pid in enumerate(test_pids):
            f.write(json.dumps({
                "pair_id": pid,
                "input_order": "ab",
                "final_prediction": {
                    "family": idx2fam[int(pf[i])],
                    "subtype": idx2sub[int(ps[i])],
                    "direction_tag": DIRECTIONS[int(pd[i])],
                    "polarity": (None if POLARITIES[int(pp[i])] == "none"
                                 else POLARITIES[int(pp[i])]),
                    "abstain": False,
                },
            }) + "\n")

    # ── THS, scored exactly as ths_score.py does ────────────────────────────
    gold_dir = np.array([_norm_dir(_direction_tag(truth[p])) for p in test_pids])
    pred_dir_c = np.array([_norm_dir(DIRECTIONS[int(d)]) for d in pd])
    gold_pol = np.array([_polarity_tag(truth[p]) for p in test_pids])
    pred_pol = np.array([POLARITIES[int(x)] for x in pp])
    # ths_score compares pred polarity to gold only when pred is truthy; a
    # predicted "none" maps to None and matches a null gold polarity.
    pol_ok = (pred_pol == gold_pol) & (pred_pol != "none")

    fam_acc = float((pf == yf_te).mean())
    sub_acc = float((ps == ys_te).mean())
    dir_acc = float((pred_dir_c == gold_dir).mean())
    pol_acc = float(pol_ok.mean())
    ths = (W_THS["family"] * fam_acc + W_THS["subtype"] * sub_acc
           + W_THS["direction"] * dir_acc + W_THS["polarity"] * pol_acc)

    res = {
        "split": args.split,
        "run_name": args.run_name,
        "test_size": len(test_pids),
        "train_size": len(train_pids),
        "epochs": args.epochs,
        "THS": ths,
        "MFS": mfs,
        "MPS": mps,
        "MPS_n": int(both_fam_ok.sum()),
        "subtype_stability": sub_stab,
        "family_acc": fam_acc,
        "subtype_acc": sub_acc,
        "direction_acc_coarse": dir_acc,
        "polarity_acc": pol_acc,
        "family_macro_f1": _macro_f1(yf_te, pf),
        "subtype_macro_f1": _macro_f1(ys_te, ps),
        "direction_macro_f1_4way": _macro_f1(yd_te, pd),
        "polarity_macro_f1": _macro_f1(yp_te, pp),
        "direction_acc_4way": float((pd == yd_te).mean()),
        "preds_path": str(pred_path.relative_to(ROOT)),
        "train_time_sec": time.time() - t0,
    }
    out = AUDIT_DIR / f"multihead_ths_{args.run_name}.json"
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    print(f"[mh-ths] wrote {out}")
    print(f"[mh-ths] wrote {pred_path}")


if __name__ == "__main__":
    main()
