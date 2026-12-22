"""Real CLIP image/text retrieval evaluation on a user-supplied labeled manifest.

Manifest:
 {"items":[{"id":"a","image":"images/a.jpg","caption":"a wind turbine"}, ...]}
 Paths are relative to manifest; each item must be independently identified.
 Reports both directions; paired captions are the only gold matches unless an
 optional relevant_ids list is supplied. Does not download a third-party dataset.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from statistics import mean
import numpy as np
from PIL import Image
from experiments.evaluate import metrics

def evaluate(manifest, k=5):
    from sentence_transformers import SentenceTransformer
    manifest=Path(manifest)
    items=json.loads(manifest.read_text())["items"]
    if len(items)<2 or len({x["id"] for x in items})!=len(items):
        raise ValueError("Provide at least two unique labeled image/caption pairs")
    if any(not x["caption"].strip() for x in items): raise ValueError("Captions cannot be empty")
    ids=[x["id"] for x in items]
    model=SentenceTransformer("clip-ViT-B-32")
    images=[]
    for item in items:
        with Image.open(manifest.parent/item["image"]) as source:
            img=source.convert("RGB"); img.thumbnail((640,640)); images.append(img.copy())
    text=model.encode([x["caption"] for x in items],convert_to_numpy=True,normalize_embeddings=True)
    visual=model.encode(images,convert_to_numpy=True,normalize_embeddings=True)
    scores=text@visual.T
    def summarize(matrix):
        rows=[]
        for i,item in enumerate(items):
            relevant=set(item.get("relevant_ids",[item["id"]]))
            if not relevant or not relevant<=set(ids): raise ValueError("Invalid relevance IDs")
            ranked=[ids[j] for j in np.argsort(-matrix[i],kind="stable")]
            rows.append(metrics(ranked,relevant,min(k,len(ids))))
        return {m:round(mean(r[m] for r in rows),4) for m in rows[0]}
    return {"model":"clip-ViT-B-32","pairs":len(items),"k":min(k,len(items)),
            "text_to_image":summarize(scores),"image_to_text":summarize(scores.T),
            "note":"Paired/relevant-ID diagnostics; report dataset provenance and label limitations."}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("manifest",type=Path);p.add_argument("--k",type=int,default=5);p.add_argument("--output",type=Path)
    a=p.parse_args()
    if not 1<=a.k<=30: p.error("k must be 1-30")
    result=evaluate(a.manifest,a.k);print(json.dumps(result,indent=2))
    if a.output: a.output.write_text(json.dumps(result,indent=2)+"\n")
