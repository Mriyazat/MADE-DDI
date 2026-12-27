"""Reproduce the two retrieval checks in Section 5 from saved single-pass and multi-pass outputs."""
from collections import Counter
from generalisation import EVAL, SPLITS, FLIP, load, records, truth
import re

def family_scores(gold, pred, skip):
    total, labels, hits = Counter(), Counter(), Counter()
    for order in pred.values():
        for k,(label,_,_,abstain) in order.items():
            if skip and abstain:
                continue
            f = gold[k][0]
            total[f]+=1
            if not abstain:
                labels[label]+=1
                hits[f]+=int(f==label)
    return sum(2*hits[f]/(total[f]+labels[f]) for f in total)/len(total)

def main():
    ids={s:{x['pair_id'] for x in records(EVAL/f'{s}_test_5000_stratified.manifest.jsonl')} for s in SPLITS.values()}
    gold=truth(set.union(*ids.values()))
    for name,s in SPLITS.items():
        path=EVAL/f'pred_phase4_prm_dpo_macro0797_{s}_test_5000_stratified_nb_abba.jsonl'
        if name=='Both-Seen':
            pred=load(path,ids[s])
            base=load(EVAL/path.name.replace('_nb_', '_NO_NEIGHBORS_'),ids[s])
            for label,source in [('with',pred),('without',base)]:
                print(label,'both orders: macro-F1 (skip abstentions, count errors), abstentions',
                      family_scores(gold,source,True),family_scores(gold,source,False),
                      sum(v[3] for order in source.values() for v in order.values()))
            continue
        # Match knn_refutation.py by keeping the first saved prediction per pair and order.
        pred = {"ab": {}, "ba": {}}
        for r in records(EVAL/f'pred_cpu_stack_{s}.jsonl'):
            p = r.get("final_prediction") or {}
            pred[r["input_order"]].setdefault(r["pair_id"], (
                p.get("family"), p.get("subtype"), p.get("direction_tag"), bool(p.get("abstain"))))
        assert all(set(side) == ids[s] for side in pred.values())
        ab,ba=pred['ab'],pred['ba']
        directional=[k for k in ids[s] if gold[k][2] in ('a_to_b','b_to_a')]
        n=sum(not ab[k][3] and not ba[k][3] and ab[k][2]==gold[k][2] and ba[k][2]==FLIP[gold[k][2]] for k in directional)
        supplied={}
        for r in records(EVAL/f'{s}_test_5000_stratified.with_neighbors.prompts.jsonl'):
            user=next(m['content'] for m in r['messages'] if m['role']=='user')
            subs=re.findall(r'→\s*[A-Za-z_]+/([^\s]+)\s+\[',user)
            if subs:
                supplied[r['pair_id']]=set(subs)
        missing=[k for k in supplied if gold[k][1] not in supplied[k]]
        correct=sum(not ab[k][3] and ab[k][1]==gold[k][1] for k in missing)
        print(name,'direction correct in both',n,len(directional),n/len(directional),
              'with retrieved labels',len(supplied),'missing',len(missing),'correct despite absence',correct)

if __name__=='__main__':
    main()
