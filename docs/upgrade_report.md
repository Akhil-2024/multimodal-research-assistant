# Academic Project Report: Multimodal Information Retrieval Using Deep Learning and RAG

## Research question
How can we combine exact-term matching and pretrained semantic representations without comparing raw scores across incompatible embedding spaces, and make retrieved evidence inspectable during RAG?

## Architecture
Input PDF, CSV table, image -> source-specific preprocessing -> text/CLIP encoders and lexical indexes -> normalized exact vector retrieval and BM25 -> RRF -> optional text cross-encoder reranker -> ranked evidence -> bounded context, citation check and extractive fallback. Image queries use the shared CLIP index. Recommendations retrieve nearest CLIP vectors excluding the input item.

## Step-by-step implementation
1. Parse selectable PDF text page-by-page with pypdf; create overlapping word-aware character chunks. IDs encode document hash, page and chunk. CSV rows preserve headers and row index; images are RGB resized and hashed to prevent duplicates.
2. Embed PDF and table passages with MiniLM. Embed shortened textual representations and image pixels with CLIP. These are separately normalized and persisted in two exact FAISS vector indexes. NumPy exact search is an explicitly different persistence backend available for offline tests.
3. Construct BM25 from text passages and image captions. Each sparse score uses query-term frequency and corpus document-length normalization.
4. Given a text query, retrieve independent top candidates. A hybrid search fuses ranks by RRF; method=dense or sparse permits ablations. Image queries search the CLIP vector index only.
5. Optional reranker uses a pretrained cross-encoder trained for passage relevance; score query and passage jointly, reorder bounded text candidates. Do not use raw reranking scores as confidence.
6. Resolve follow-up pronouns using the prior user question, not previous assistant claims. Number current evidence and cap context length. Generate only if API configured; citation ID verification can trigger deterministic extractive fallback. The validator cannot prove any claim entails its cited passage.
7. Expose source text, file/page/row, channel rank, score, trace and optional answer using FastAPI/Streamlit. Persist session messages in SQLite.
8. Compare methods on labeled queries with Recall@K, Precision@K, MRR, nDCG and latency. Use independent public multimodal corpora or independently labeled data for research-quality results.

## Evaluation
Offline experiment: 12 manually authored engineering snippets and 14 manually labeled queries, K=3. The hash embedding is non-neural. BM25 and hybrid each obtained Recall@3=1.0 and MRR@3=1.0; non-neural hash baseline obtained 0.9643 for both. BM25 and hybrid tie. Small corpus and easy lexical matches prevent claims of superiority or out-of-domain generalization.
A real MiniLM/cross-encoder runner and real CLIP paired-manifest runner are implemented but not executed here. The RAG export prepares evidence for independent evaluator scoring; citation IDs valid is not faithfulness. Automated mocked-encoder tests verify data flows and guard behavior, not the neural representations.

## Example walkthrough
Question: "North facility particulate emissions." Ingest demo_table.csv. CSV row 1 is serialized as facility=North | equipment=Boiler | metric=particulate emissions | value=18 | unit=mg/Nm3. BM25 matches the rare terms; dense retrieval can find semantic paraphrases once models are loaded. RRF combines rank positions. A text-only reranker can score the query-row pair. The retrieved row is returned with source filename and row reference. If asked in RAG chat, an evidence reference [1] is included and checked. This is retrieval, not an emissions calculation.

## Interview explanation (about 90 seconds)
"Basically, I wanted to address the limitations of keyword-only search and simple PDF chat. I built a multimodal retrieval framework that parses PDFs into overlapping chunks, serializes CSV tables into rows and loads images. I use MiniLM for text embeddings and CLIP for image-text alignment. Vectors are L2 normalized and stored in separate FAISS indexes. To improve exact keyword retrieval I added BM25, then combine ranked candidates with Reciprocal Rank Fusion because the raw scores have different scales. I also implemented optional cross-encoder reranking for text candidates. For RAG, I construct a bounded context from retrieved sources and validate numbered citation IDs; if generated citations are invalid, the system returns evidence excerpts. The API returns retrieval channels, source references and latency. I included a reproducible evaluation framework and tested the pipeline offline. The current measured benchmark uses a small original non-neural text corpus, so the next step is a larger independent real-model multimodal experiment."

## Interview questions
- **Why CLIP and MiniLM?** CLIP aligns vision/text in one embedding space; MiniLM specializes in text retrieval.
- **Why BM25 and dense retrieval?** Lexical matching handles exact words and IDs; semantic embeddings handle related concepts and paraphrases.
- **Why RRF?** Rank aggregation avoids direct comparison of raw score scales.
- **Bi-encoder vs cross-encoder?** Bi-encoder embeds items independently for fast reuse; cross-encoder jointly processes pairs for relevance, with more computation.
- **How do you evaluate?** Recall measures coverage, MRR first relevant rank, nDCG rewards higher ranks and multi-relevance, precision fraction of the result budget that is relevant. Use independent gold labels.
- **How reduce hallucinations?** Ground answer in retrieved context, preserve provenance, validate citation IDs and abstain/fallback; citation existence is not proof of factuality.
- **Did you train CLIP?** No; pretrained encoders were integrated. Real neural model results must be run and reported separately.
