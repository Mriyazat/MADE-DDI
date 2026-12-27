"""Leave-one-teacher-out (LOTO) sensitivity of the consensus SFT target.

Tests the stability of selected labels. The student is not retrained.

Method (faithful re-implementation of src/teacher/merge_consensus._select_winner):
  * Baseline: run winner selection with all 3 teachers.
  * LOTO: for each teacher t, drop t and re-run selection on the other 2.
  * Report, per LOTO condition:
      - % of pairs whose SELECTED winning family changes vs the 3-teacher target
      - % of pairs whose full (family, subtype, direction) target changes
      - corpus quality: gold-family accuracy + full-correct tier rate
      - how often the dropped teacher was the one that had provided the winner

Selection priority (identical to production merge):
  family_match(pred==gold) desc, tier_rank desc, final_plus desc, geomean_plus desc

Run:
  python scripts/teacher_loto_sensitivity.py \
      --teacher_dir outputs/teacher \
      --pattern 'critic_phase4_train_targeted_*.reranked.jsonl'
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

TIER_RANK = {
    "full_correct": 3,
    "family_correct": 2,
    "near_miss": 1,
    "abstention": 0,
    "drop": -1,
}


def teacher_id(path: str) -> str:
    name = Path(path).stem
    for pref in ("critic_phase4_train_targeted_", "critic_phase4_targeted_", "critic_"):
        if name.startswith(pref):
            name = name[len(pref):]
            break
    return name.replace(".reranked", "")


def final_pred(parsed):
    if not isinstance(parsed, dict):
        return None
    fa = parsed.get("final_answer")
    if not isinstance(fa, dict):
        return None
    return {
        "family": fa.get("family"),
        "subtype": fa.get("subtype"),
        "direction_tag": fa.get("direction_tag"),
        "abstain": bool(fa.get("abstain", False)),
    }


def select_winner(records_by_teacher, gold_family, min_score=0.0):
    """Return (teacher, winner_candidate_dict) or (None, None)."""
    cands = []
    for tid, w in records_by_teacher.items():
        wc = w["winner_candidate"]
        score = w["score"].get("final_plus", 0.0)
        score_alt = w["score"].get("geomean_plus", 0.0)
        tier = wc.get("tier", "drop")
        pred = final_pred(wc.get("parsed"))
        fmatch = (pred is not None and pred.get("family") == gold_family
                  and not pred.get("abstain"))
        cands.append({
            "teacher": tid, "wc": wc, "tier": tier, "score": score,
            "score_alt": score_alt, "family_match": fmatch,
        })
    fit = [c for c in cands if c["score"] >= min_score and c["tier"] != "drop"]
    if not fit:
        return None, None
    fit.sort(key=lambda c: (c["family_match"], TIER_RANK.get(c["tier"], -1),
                            c["score"], c["score_alt"]), reverse=True)
    return fit[0]["teacher"], fit[0]["wc"]


def target_tuple(wc):
    """The supervised target = gold labels (that's what SFT learns), but the
    *trace* comes from the winning teacher. We track both the winner family
    (which trace text is used) and gold to score corpus quality."""
    pred = final_pred(wc.get("parsed")) or {}
    return {
        "win_family": pred.get("family"),
        "win_subtype": pred.get("subtype"),
        "win_direction": pred.get("direction_tag"),
        "gold_family": wc.get("gold_family"),
        "gold_subtype": wc.get("gold_subtype"),
        "gold_direction": wc.get("gold_direction"),
        "tier": wc.get("tier", "drop"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher_dir", required=True)
    ap.add_argument("--pattern", default="critic_phase4_train_targeted_*.reranked.jsonl")
    ap.add_argument("--out_md", default=None)
    args = ap.parse_args()

    paths = sorted(glob.glob(str(Path(args.teacher_dir) / args.pattern)))
    if len(paths) < 3:
        raise SystemExit(f"need >=3 critic files, found {len(paths)}: {paths}")
    print(f"[loto] teacher files ({len(paths)}):")
    for p in paths:
        print("   ", teacher_id(p), "->", Path(p).name)

    # by_pair[pid][tid] = record (keep higher final_plus on dup)
    by_pair = defaultdict(dict)
    for p in paths:
        tid = teacher_id(p)
        with open(p) as f:
            for line in f:
                if not line.strip():
                    continue
                w = json.loads(line)
                pid = w["pair_id"]
                if tid in by_pair[pid]:
                    if w["score"].get("final_plus", 0.0) <= by_pair[pid][tid]["score"].get("final_plus", 0.0):
                        continue
                by_pair[pid][tid] = w

    teachers = sorted({teacher_id(p) for p in paths})
    print(f"[loto] teachers: {teachers}; pairs: {len(by_pair):,}")

    # Baseline (all 3) selection
    baseline = {}
    for pid, bt in by_pair.items():
        gold = next(iter(bt.values()))["winner_candidate"].get("gold_family")
        tid, wc = select_winner(bt, gold)
        if wc is None:
            continue
        rec = target_tuple(wc)
        rec["winning_teacher"] = tid
        baseline[pid] = rec

    n = len(baseline)
    base_fam_acc = sum(1 for r in baseline.values() if r["win_family"] == r["gold_family"]) / n
    base_full = sum(1 for r in baseline.values() if r["tier"] == "full_correct") / n

    # LOTO conditions: drop each single teacher
    loto_rows = []
    for drop in teachers:
        keep = [t for t in teachers if t != drop]
        fam_changed = tuple_changed = winner_was_dropped = 0
        loo_fam_ok = loo_full = 0
        counted = 0
        for pid, bt in by_pair.items():
            if pid not in baseline:
                continue
            sub = {t: bt[t] for t in keep if t in bt}
            if not sub:
                continue
            counted += 1
            winner_was_dropped += int(baseline[pid]["winning_teacher"] == drop)
            gold = next(iter(bt.values()))["winner_candidate"].get("gold_family")
            _, wc = select_winner(sub, gold)
            if wc is None:
                # no winner left -> both remaining unfit; count as full change
                fam_changed += 1
                tuple_changed += 1
                continue
            r = target_tuple(wc)
            b = baseline[pid]
            if r["win_family"] != b["win_family"]:
                fam_changed += 1
            if (r["win_family"], r["win_subtype"], r["win_direction"]) != \
               (b["win_family"], b["win_subtype"], b["win_direction"]):
                tuple_changed += 1
            if r["win_family"] == r["gold_family"]:
                loo_fam_ok += 1
            if r["tier"] == "full_correct":
                loo_full += 1
        loto_rows.append({
            "dropped": drop,
            "counted": counted,
            "family_change_pct": 100 * fam_changed / counted,
            "tuple_change_pct": 100 * tuple_changed / counted,
            "winner_from_dropped_pct": 100 * winner_was_dropped / counted,
            "loo_gold_family_acc": loo_fam_ok / counted,
            "loo_full_correct": loo_full / counted,
        })

    # k-agreement histogram (committed winners across teachers)
    k_hist = Counter()
    for pid, bt in by_pair.items():
        fams = Counter()
        for w in bt.values():
            pred = final_pred(w["winner_candidate"].get("parsed"))
            if pred and not pred["abstain"] and pred.get("family"):
                fams[pred["family"]] += 1
        k = fams.most_common(1)[0][1] if fams else 0
        k_hist[k] += 1

    lines = [
        "# Leave-one-teacher-out (LOTO) sensitivity of the consensus SFT target",
        "",
        f"- Teacher files: {len(paths)} ({', '.join(teachers)})",
        f"- Pairs with a 3-teacher winner: **{n:,}**",
        f"- 3-teacher corpus quality: gold-family acc **{base_fam_acc:.3f}**, "
        f"full-correct tier **{base_full:.3f}**",
        "",
        "## Family-agreement histogram (max teachers agreeing on a family)",
        "",
        "| k_family | pairs | share |",
        "|---|---:|---:|",
    ]
    for k in sorted(k_hist):
        lines.append(f"| {k} | {k_hist[k]:,} | {100*k_hist[k]/len(by_pair):.1f}% |")
    lines += [
        "",
        "## Effect of dropping each single teacher",
        "",
        "| Dropped teacher | pairs | family target Δ | full-tuple target Δ | "
        "winner had come from dropped | gold-family acc (2-teacher) | full-correct (2-teacher) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in loto_rows:
        lines.append(
            f"| {r['dropped']} | {r['counted']:,} | {r['family_change_pct']:.1f}% | "
            f"{r['tuple_change_pct']:.1f}% | {r['winner_from_dropped_pct']:.1f}% | "
            f"{r['loo_gold_family_acc']:.3f} | {r['loo_full_correct']:.3f} |")
    mean_fam = sum(r["family_change_pct"] for r in loto_rows) / len(loto_rows)
    mean_tuple = sum(r["tuple_change_pct"] for r in loto_rows) / len(loto_rows)
    lines += [
        "",
        f"- **Mean family-target change when any single teacher is removed: {mean_fam:.1f}%**",
        f"- **Mean full-tuple target change: {mean_tuple:.1f}%**",
        "",
        "A missing replacement counts as a change. These rates measure selection stability only.",
    ]
    out_md = Path(args.out_md) if args.out_md else (
        Path(__file__).resolve().parents[1] / "outputs/audit/teacher_loto_sensitivity.md"
    )
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n[loto] wrote {out_md}")


if __name__ == "__main__":
    main()
