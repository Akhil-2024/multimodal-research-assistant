"""Reproducible retrieval benchmark. Default is explicitly NON-neural.

Use --real-model to download MiniLM and (optionally) CLIP/CrossEncoder.
No accuracy claim from the offline character-hash proxy applies to those models.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from backend.retrieval import BM25, fuse, rerank_text
from backend.evidence import numbered, citation_check, extractive_answer

ROOT=Path(__file__).resolve().parent
def proxy(texts,dimension=512):
    """Deterministic, non-neural character-trigram baseline."""
    x=np.zeros((len(texts),dimension),dtype=np.float32)
    for i,text in enumerate(texts):
        s=" "+" ".join(text.lower().split())+" "
        for j in range(len(s)-2):
            h=hashlib.blake2b(s[j:j+3].encode(),digest_size=8).digest()
            x[i,int.from_bytes(h,"little")%dimension]+=1
    norm=np.linalg.norm(x,axis=1,keepdims=True)
    return x/np.maximum(norm,1e-8)

def metrics(ranked,relevant,k):
    if not relevant: raise ValueError("A retrieval query requires at least one gold relevant item")
    ids=list(dict.fromkeys(ranked))[:k]
    matched=[int(i in relevant) for i in ids]
    dcg=sum(h/math.log2(j+2) for j,h in enumerate(matched))
    ideal=sum(1/math.log2(j+2) for j in range(min(k,len(relevant))))
    return {"recall":sum(matched)/len(relevant),"precision":sum(matched)/k,
            "mrr":next((1/(j+1) for j,h in enumerate(matched) if h),0),
            "ndcg":dcg/ideal,"hit":int(any(matched))}

def evaluate(path=ROOT/"corpus.json",real_model=False,rerank=False,k=3,output=None):
    corpus=json.loads(Path(path).read_text())
    docs=corpus["documents"];questions=corpus["queries"]
    model=None
    if real_model:
        from sentence_transformers import SentenceTransformer
        model=SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    if rerank and not real_model: raise ValueError("Neural rerank requires --real-model")
    cross=None
    if rerank:
        from sentence_transformers import CrossEncoder
        cross=CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    encode=(lambda t:model.encode(t,normalize_embeddings=True,convert_to_numpy=True)) if model else proxy
    vectors=encode([d["text"] for d in docs]);sparse=BM25([d["text"] for d in docs])
    modes=["dense","bm25","hybrid"]+(["hybrid_rerank"] if rerank else [])
    records={m:[] for m in modes}
    for q in questions:
        query=q["query"];relevant=set(q["relevant"])
        for mode in modes:
            start=perf_counter();channels=[];candidate_k=min(len(docs),max(20,k*4))
            if mode!="bm25":
                scores=vectors@encode([query])[0]
                order=np.argsort(-scores,kind="stable")[:candidate_k]
                channels.append(("dense",[{**docs[int(i)],"score":float(scores[i])} for i in order]))
            if mode!="dense":
                channels.append(("bm25",[{**docs[i],"score":s} for i,s in sparse.rank(query,candidate_k)]))
            hits=fuse(channels,candidate_k if mode=="hybrid_rerank" else k)
            if mode=="hybrid_rerank": hits=rerank_text(query,hits,cross,k)
            latency=(perf_counter()-start)*1000
            ids=[x["id"] for x in hits]
            source=numbered([{**h,"source_file":h["id"],"page":None} for h in hits])
            citation=citation_check(extractive_answer(source),source)
            records[mode].append({"query":query,"relevant":sorted(relevant),"retrieved":ids,
                **metrics(ids,relevant,k),"latency_ms":latency,
                "extractive_citation_ids_valid":citation["all_citations_valid"]})
    summary={}
    for mode,rows in records.items():
        summary[mode]={m:round(float(np.mean([r[m] for r in rows])),4)
                       for m in ("recall","precision","mrr","ndcg","hit","extractive_citation_ids_valid")}
        summary[mode]["median_latency_ms"]=round(median(r["latency_ms"] for r in rows),3)
    result={"dataset":corpus["description"],"documents":len(docs),"queries":len(questions),"k":k,
            "embedding_model":"all-MiniLM-L6-v2" if real_model else "non-neural char-trigram hash proxy",
            "reranker":"ms-marco-MiniLM-L-6-v2" if rerank else None,
            "warning":"Synthetic text-only benchmark. Citation ID validity does not measure semantic faithfulness; latency is local. No CLIP or generated-answer quality claim.",
            "summary":summary,"records":records}
    out=Path(output or ROOT/("results_real.json" if real_model else "results_offline.json"))
    out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(summary,indent=2));return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--corpus",type=Path,default=ROOT/"corpus.json")
    p.add_argument("--real-model",action="store_true")
    p.add_argument("--rerank",action="store_true")
    p.add_argument("--k",type=int,default=3)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    if not 1<=a.k<=30: p.error("k must be 1-30")
    evaluate(a.corpus,a.real_model,a.rerank,a.k,a.output)
