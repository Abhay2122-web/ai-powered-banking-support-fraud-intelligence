"""Evaluate category-aware retrieval against curated expected source IDs.
This measures retrieval only, not generated answer correctness.
"""
import json
from src.rag_engine import BankingRAG
from src.config import DATA_DIR, MODEL_DIR

def evaluate(k=4):
    cases=json.loads((DATA_DIR/'06_rag_eval_cases.json').read_text(encoding='utf-8'))
    rag=BankingRAG(); rows=[]; hits=0; reciprocal=[]
    for case in cases:
        results=rag.retrieve(case['query'],k=k,intent=case.get('category'))
        sources=[x['source'] for x in results]
        relevant=set(case['relevant_source_ids'])
        rank=next((i+1 for i,x in enumerate(results) if x['source'] in relevant),None)
        found=rank is not None; hits+=int(found); reciprocal.append(1/rank if rank else 0.0)
        rows.append({'query':case['query'],'category':case.get('category'),'relevant_ids':sorted(relevant),
                     'retrieved_sources':sources,'ranked_scores':[round(x['rank_score'],4) for x in results],
                     'hit_at_k':found,'reciprocal_rank':1/rank if rank else 0.0})
    report={'evaluation':'category-aware curated QA source-ID retrieval evaluation','cases':len(cases),'k':k,
            'recall_at_k':hits/len(cases) if cases else 0.0,
            'mrr_at_k':sum(reciprocal)/len(reciprocal) if reciprocal else 0.0,
            'case_results':rows,
            'limitations':'Measures expected-source retrieval only. It does not measure answer correctness, factuality, policy currency, or real-world banking performance.'}
    MODEL_DIR.mkdir(exist_ok=True)
    (MODEL_DIR/'rag_evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report

if __name__=='__main__':
    report=evaluate()
    print(json.dumps({k:v for k,v in report.items() if k!='case_results'},indent=2))
