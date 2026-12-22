"""Independent sparse retrieval, calibrated-by-rank fusion, and optional reranking."""
from __future__ import annotations
import math
import re
from collections import Counter
import numpy as np

def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[.-][a-z0-9]+)*", text.lower())

class BM25:
    """Okapi BM25, using positive IDF and document-length normalization."""
    def __init__(self, documents, k1=1.5, b=.75):
        self.docs=[Counter(tokenize(d)) for d in documents]
        self.k1,self.b=k1,b
        self.lengths=[sum(d.values()) for d in self.docs]
        self.avgdl=sum(self.lengths)/max(1,len(self.docs)) or 1
        df=Counter(t for doc in self.docs for t in doc)
        self.idf={t: math.log1p((len(self.docs)-n+.5)/(n+.5)) for t,n in df.items()}

    def rank(self, query, top_k=20):
        terms=set(tokenize(query))
        hits=[]
        for i,doc in enumerate(self.docs):
            norm=self.k1*(1-self.b+self.b*self.lengths[i]/self.avgdl)
            score=sum(self.idf[t]*doc[t]*(self.k1+1)/(doc[t]+norm)
                      for t in terms if t in doc)
            if score>0:
                hits.append((i,score))
        return sorted(hits,key=lambda x:(-x[1],x[0]))[:top_k]

def fuse(ranked_lists, top_k, k=60):
    """Merge ordered lists by ID; retain per-channel score and rank for audit."""
    if top_k<1 or k<1: raise ValueError("Invalid fusion bounds")
    hits={}
    for channel,items in ranked_lists:
        seen=set()
        for rank,item in enumerate(items,1):
            ident=item['id']
            if ident in seen: continue
            seen.add(ident)
            if ident not in hits:
                hits[ident]={**item,'fusion_score':0.0,'retrieval_channels':{}}
            record=hits[ident]
            record['fusion_score']+=1/(k+rank)
            record['retrieval_channels'][channel]={'rank':rank,'score':item.get('score')}
    return sorted(hits.values(),key=lambda x:(-x['fusion_score'],x['id']))[:top_k]

def rerank_text(query, candidates, model, top_k):
    """Cross-encoder compares question and candidate passage jointly."""
    if not candidates: return []
    scores=np.asarray(model.predict([(query,x['text']) for x in candidates]),dtype=float).reshape(-1)
    if len(scores)!=len(candidates) or not np.isfinite(scores).all():
        raise ValueError("Cross-encoder returned invalid scores")
    return sorted(({**hit,'rerank_score':float(score)} for hit,score in zip(candidates,scores)),
                  key=lambda x:(-x['rerank_score'],x['id']))[:top_k]

def contextual_query(question, history):
    """Conservative local follow-up expansion; history is not source evidence."""
    previous=next((x['content'] for x in reversed(history) if x['role']=='user'),'')
    if previous and re.search(r"\b(it|its|they|them|that|this|those|these|former|latter)\b|^\s*(what about|and |why\b|how so)",question,re.I):
        return previous[:1000]+"\n"+question, True
    return question,False
