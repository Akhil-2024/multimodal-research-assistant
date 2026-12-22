"""No downloaded models, external LLM calls, or FAISS requirement for these tests."""
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject
from backend.api import app,get_service
from backend.platform import MultimodalService
from backend.retrieval import BM25,fuse,rerank_text,contextual_query
from backend.evidence import numbered,citation_check
from experiments.evaluate import metrics,proxy

class Encoder:
    def encode(self,items,**kwargs):
        return proxy(["red square" if isinstance(x,Image.Image) else str(x) for x in items])
class Reranker:
    def predict(self,pairs): return [float("turbine" in text.lower()) for q,text in pairs]

def pdf(text):
    writer=PdfWriter();page=writer.add_blank_page(width=400,height=250)
    font=DictionaryObject({NameObject("/Type"):NameObject("/Font"),
                           NameObject("/Subtype"):NameObject("/Type1"),
                           NameObject("/BaseFont"):NameObject("/Helvetica")})
    page[NameObject("/Resources")]=DictionaryObject({
        NameObject("/Font"):DictionaryObject({NameObject("/F1"):writer._add_object(font)})})
    stream=DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 20 200 Td ({text}) Tj ET".encode())
    page[NameObject("/Contents")]=writer._add_object(stream)
    buf=io.BytesIO();writer.write(buf);return buf.getvalue()

def image():
    stream=io.BytesIO();Image.new("RGB",(24,24),"red").save(stream,"PNG");return stream.getvalue()

class UpgradeTests(TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.encoder=patch("backend.platform.SentenceTransformer",return_value=Encoder())
        self.encoder.start();self.addCleanup(self.encoder.stop)
        self.cross=patch("backend.platform.CrossEncoder",return_value=Reranker())
        self.cross.start();self.addCleanup(self.cross.stop)
        self.env=patch.dict(os.environ,{"OPENAI_API_KEY":""});self.env.start();self.addCleanup(self.env.stop)
        self.service=MultimodalService(Path(self.temp.name))
        app.dependency_overrides[get_service]=lambda:self.service
        self.addCleanup(app.dependency_overrides.clear)
        self.client=TestClient(app)
        self.addCleanup(self.client.close)

    def ingest(self):
        for name,text in [("wind.pdf","Wind turbine pitch control adjusts rotor speed."),
                          ("robot.pdf","Indoor mobile robot magnetic localization uses sensor fusion.")]:
            r=self.client.post("/documents/pdf",files={"file":(name,pdf(text),"application/pdf")})
            self.assertEqual(r.status_code,200,r.text)

    def test_bm25(self):
        self.assertEqual(BM25(["wind turbine pitch","robot sensor fusion"]).rank("turbine")[0][0],0)
        self.assertEqual(BM25(["wind","robot"]).rank("unknown"),[])

    def test_fusion(self):
        a=[{"id":"x","score":99},{"id":"y","score":1}]
        b=[{"id":"y","score":.9}]
        r=fuse([("bm25",a),("dense",b)],2)
        self.assertEqual(r[0]["id"],"y")
        self.assertEqual(set(r[0]["retrieval_channels"]),{"bm25","dense"})

    def test_real_pdf_and_hybrid(self):
        self.ingest()
        for method in ("dense","sparse","hybrid"):
            r=self.client.post("/search/text",json={"query":"wind turbine pitch","modality":"text","method":method})
            self.assertEqual(r.status_code,200,r.text)
            self.assertEqual(r.json()["results"][0]["source_file"],"wind.pdf")
        self.assertEqual(self.client.post("/documents/pdf",files={"file":("copy.pdf",pdf("Wind turbine pitch control adjusts rotor speed."),"application/pdf")}).json()["chunks_added"],0)

    def test_reranking(self):
        self.ingest()
        r=self.client.post("/search/text",json={"query":"wind turbine","modality":"text","rerank":True})
        self.assertEqual(r.status_code,200,r.text)
        hit=r.json()["results"][0]
        self.assertEqual(hit["source_file"],"wind.pdf")
        self.assertIn("rerank_score",hit)
        self.assertEqual(self.client.post("/search/text",json={"query":"wind","modality":"all","rerank":True}).status_code,400)

    def test_csv_and_refresh(self):
        self.ingest()
        self.client.post("/search/text",json={"query":"turbine","modality":"text","method":"sparse"})
        payload=b"region,revenue\nNorth,120\nSouth,80\n"
        r=self.client.post("/documents/csv",files={"file":("sales.csv",payload,"text/csv")})
        self.assertEqual(r.status_code,200,r.text);self.assertEqual(r.json()["chunks_added"],2)
        rr=self.client.post("/search/text",json={"query":"North revenue","method":"sparse","modality":"text"})
        self.assertEqual(rr.json()["results"][0]["row"],1)
        self.assertEqual(rr.json()["results"][0]["source_file"],"sales.csv")
        dup=self.client.post("/documents/csv",files={"file":("copy.csv",payload,"text/csv")})
        self.assertEqual(dup.json()["chunks_added"],0)
        invalid=self.client.post("/documents/csv",files={"file":("bad.csv",b"a,b\n1\n","text/csv")})
        self.assertEqual(invalid.status_code,400)

    def test_citation_followup_and_persistence(self):
        self.ingest()
        r=self.client.post("/chat",json={"question":"wind turbine pitch","session_id":"demo","method":"sparse"})
        self.assertEqual(r.status_code,200,r.text)
        self.assertTrue(r.json()["citation_validation"]["all_citations_valid"])
        self.assertEqual(r.json()["sources"][0]["reference"],"wind.pdf p.1")
        follow=self.client.post("/chat",json={"question":"How does it work?","session_id":"demo","method":"sparse"}).json()
        self.assertTrue(follow["query_expanded"]);self.assertIn("wind turbine",follow["retrieval_query"])
        other=self.client.post("/chat",json={"question":"How does it work?","session_id":"other","method":"sparse"}).json()
        self.assertFalse(other["query_expanded"])
        self.assertFalse(citation_check("Incorrect [999]",r.json()["sources"])["all_citations_valid"])
        restarted=MultimodalService(Path(self.temp.name))
        self.assertEqual(restarted.stats()["text_chunks"],2)
        self.assertEqual(restarted.search_text("wind turbine",modality="text",method="sparse")[0]["source_file"],"wind.pdf")

    def test_crossmodal_and_caption(self):
        self.ingest()
        r=self.client.post("/documents/image",files={"file":("square.png",image(),"image/png")},data={"caption":"red square diagram"})
        self.assertEqual(r.status_code,200,r.text)
        item=r.json()["item_id"]
        res=self.client.post("/search/text",json={"query":"red square","modality":"image","method":"hybrid"})
        self.assertEqual(res.json()["results"][0]["id"],item)
        res=self.client.post("/search/image",files={"file":("query.png",image(),"image/png")},data={"modality":"text"})
        self.assertEqual(res.status_code,200,res.text);self.assertTrue(res.json()["results"])
        self.assertEqual(self.client.get("/assets/"+item).status_code,200)
        self.assertTrue(all(h["id"]!=item for h in self.client.get("/recommend/"+item).json()["results"]))

    def test_metric_math(self):
        m=metrics(["a","x","b"],{"a","b"},3)
        self.assertEqual(m["recall"],1);self.assertAlmostEqual(m["precision"],2/3)
        self.assertEqual(m["mrr"],1)

    def test_invalid_citation_fallback_mock(self):
        self.ingest()
        import sys
        response=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Invented [999]"))])
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs:response)))
        with patch.dict(os.environ,{"OPENAI_API_KEY":"test-key"}),patch.dict(sys.modules,{"openai":SimpleNamespace(OpenAI=lambda **kwargs:client)}):
            r=self.client.post("/chat",json={"question":"wind turbine","method":"sparse"}).json()
        self.assertEqual(r["mode"],"citation_fallback")
        self.assertNotIn("[999]",r["answer"])

if __name__=="__main__": main()
