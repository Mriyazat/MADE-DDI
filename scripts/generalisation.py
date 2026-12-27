"""Recompute single-pass and reranking counts from local evaluation artefacts."""
from pathlib import Path
import json
import os
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
HERE = Path(__file__).resolve().parent
DDI = Path(os.environ.get("DDI_ROOT", HERE.parent))
OUT = DDI / "outputs"
EVAL = OUT / "eval_prompts"
SPLITS = {"Both-Seen":"random_full", "Any-New":"drug_cold", "Both-New":"pair_cold"}
FLIP = {"a_to_b":"b_to_a","b_to_a":"a_to_b","bidirectional":"bidirectional","n/a":"n/a"}
NBOOT = 10000

def records(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)

def truth(ids):
    labels = {}
    wanted = pa.array(sorted(ids))
    cols = "pair_id a_id b_id family subtype bidirectional subject_drugbank_id object_drugbank_id".split()
    for batch in pq.ParquetFile(DDI / "data_processed/labels_hierarchical.parquet").iter_batches(columns=cols):
        for row in batch.filter(pc.is_in(batch.column("pair_id"),value_set=wanted)).to_pylist():
            a,b = row["a_id"],row["b_id"]
            assert row["pair_id"] == a+"|"+b
            direction = "bidirectional" if row["bidirectional"] else {
                (a,b):"a_to_b",(b,a):"b_to_a"
            }[row["subject_drugbank_id"],row["object_drugbank_id"]]
            labels[row["pair_id"]] = (row["family"],row["subtype"],direction)
    assert set(labels)==ids
    return labels

def load(path, ids, rerank=False, last=False):
    pred = {"ab":{}, "ba":{}}
    for row in records(path):
        k,order = row["pair_id"],row["input_order"].lower()
        assert k in ids
        if k in pred[order]:
            assert rerank
            if not last:
                continue
        if rerank:
            r = row["rerank"]
            assert r["n_candidates"] == 4 and r["metric"] == "geomean_plus"
            candidates = r["candidates"]
            assert r["chosen_idx"] == max(range(4),key=lambda i: (
                candidates[i]["parse_ok"],candidates[i]["prm_geomean"]))
        p = row.get("final_prediction") or {}
        pred[order][k] = (p.get("family"),p.get("subtype"),p.get("direction_tag"),bool(p.get("abstain")))
    assert pred["ab"].keys()==set(ids)
    if pred["ba"]:
        assert pred["ba"].keys()==set(ids)
    return pred

def evaluate(pred, gold, ids):
    ab,ba = pred["ab"],pred["ba"]
    exact = np.array([ab[k][:3]==gold[k] and not ab[k][3] for k in ids],dtype=int)
    result = {"exact_count":int(exact.sum()), "exact":float(exact.mean())}
    if ba:
        # Same eligibility and tag permutation as baseline_multihead_ths.py.
        eligible = [k for k in ids if ab[k][0]==ba[k][0]==gold[k][0]]
        agree = sum(FLIP.get(ab[k][2],"?")==ba[k][2] for k in eligible)
        result.update(eligible=len(eligible), agree_count=agree, agreement=agree/len(eligible))
    return result,exact

def interval(difference, families, rng):
    # Resample pairs jointly within family. Each paired difference is -1, 0, or 1.
    total = np.zeros(NBOOT)
    for f in sorted(set(families)):
        d = difference[families==f]
        counts = np.bincount(d+1,minlength=3)
        draws = rng.multinomial(len(d), counts/len(d),size=NBOOT)
        total += draws[:,2]-draws[:,0]
    return np.quantile(total/len(difference),[.025,.975]).tolist()

def compute():
    groups = {s:{r["pair_id"] for r in records(EVAL/f"{s}_test_5000_stratified.manifest.jsonl")} for s in SPLITS.values()}
    gold = truth(set.union(*groups.values()))
    rng = np.random.default_rng(42)
    results = {}
    for name,s in SPLITS.items():
        ids = groups[s]
        assert len(ids)==5000
        ordered = sorted(ids)
        families = np.array([gold[k][0] for k in ordered])
        audit = json.loads((OUT/f"audit/multihead_ths_mh_ths_{s}.json").read_text())
        assert audit["test_size"]==len(ids)
        baseline = load(DDI/audit["preds_path"],ids)
        mlp,x = evaluate(baseline,gold,ordered)
        assert np.isclose(np.mean([baseline["ab"][k][0]==gold[k][0] for k in ordered]),audit["family_acc"])
        mlp.update(agreement=audit["MPS"],eligible=audit["MPS_n"],
                   agree_count=round(audit["MPS"]*audit["MPS_n"]))
        results[name] = {"pairs":len(ids),"MLP":mlp}
        for label,suffix in [("MADE",""),("rerank4_first","_rerank4"),("rerank4_last","_rerank4")]:
            path = EVAL/f"pred_phase4_prm_dpo_macro0797_{s}_test_5000_stratified_nb{suffix}_abba.jsonl"
            pred = load(path,ids,bool(suffix),label.endswith("_last"))
            m,y = evaluate(pred,gold,ordered)
            m.update(difference=float((y-x).mean()),ci95=interval(y-x,families,rng))
            results[name][label]=m
        print(name,results[name])
    return results


if __name__ == "__main__":
    compute()
