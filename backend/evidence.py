"""Bounded, source-labelled context and citation validation.

Citation syntax validation is not semantic entailment or a factuality guarantee.
"""
import re
CITATION=re.compile(r"\[(\d+)\]")

def reference(hit):
    if hit.get("page") is not None: return f"{hit['source_file']} p.{hit['page']}"
    if hit.get("row") is not None: return f"{hit['source_file']} row {hit['row']}"
    return hit["source_file"]

def numbered(sources):
    return [{**hit,"citation_id":i,"reference":reference(hit)} for i,hit in enumerate(sources,1)]

def evidence_context(sources, max_chars=12000):
    pieces=[];size=0;included=[]
    for hit in sources:
        prefix=f"[{hit['citation_id']}] {hit['reference']}: "
        room=min(1800,max_chars-size-len(prefix)-2)
        if room<=0: break
        part=prefix+hit['text'][:room]
        pieces.append(part);included.append(hit);size+=len(part)+2
    return "\n\n".join(pieces),included

def citation_check(answer,sources):
    ids=[int(x) for x in CITATION.findall(answer)]
    valid={s['citation_id'] for s in sources}
    return {"citation_ids":sorted(set(ids)),"valid_ids":sorted(set(ids)&valid),
            "invalid_ids":sorted(set(ids)-valid),
            "has_valid_citation":bool(set(ids)&valid),
            "all_citations_valid":bool(ids) and set(ids)<=valid}

def extractive_answer(sources):
    if not sources: return "No indexed textual evidence was found."
    return "Retrieved evidence (not a generated answer):\n\n"+"\n\n".join(
        f"[{h['citation_id']}] {h['reference']}: {h['text'][:500]}" for h in sources[:5])
