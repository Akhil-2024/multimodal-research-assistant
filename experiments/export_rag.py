"""Export actual API retrieval/answer traces for independent RAG evaluation.

The output uses question, response and retrieved_contexts fields; add independent
reference answers and use a separately configured evaluator (e.g. RAGAS).
This script does not calculate a semantic faithfulness score.
"""
import argparse
import json
from pathlib import Path
import urllib.request

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--base-url",default="http://127.0.0.1:8000")
    p.add_argument("--questions",type=Path,required=True,help="JSON list of strings or objects with question/reference")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    questions=json.loads(a.questions.read_text())
    records=[]
    for q in questions:
        record={"question":q} if isinstance(q,str) else q
        data=json.dumps({"question":record["question"],"method":"hybrid"}).encode()
        req=urllib.request.Request(a.base_url.rstrip("/")+"/chat",data=data,headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(req,timeout=180) as response:
            hit=json.load(response)
        records.append({"user_input":record["question"],"response":hit["answer"],
                        "retrieved_contexts":[x["text"] for x in hit["sources"]],
                        "reference":record.get("reference"),"mode":hit["mode"],
                        "citation_validation":hit["citation_validation"],"trace":hit["trace"]})
    a.output.write_text("\n".join(json.dumps(x,ensure_ascii=False) for x in records)+"\n")
    print(f"Exported {len(records)} evaluations (no semantic scores).")
