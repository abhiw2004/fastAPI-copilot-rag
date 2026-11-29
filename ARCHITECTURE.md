# Architecture Overview

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        USER QUESTION                              │
└────────────────────────────┬──────────────────────────────────────┘
                             │
                             v
┌─────────────────────────────────────────────────────────────────┐
│                    RETRIEVAL STAGE                                │
│                                                                   │
│  ┌──────────────────┐              ┌──────────────────┐         │
│  │ Dense Retriever  │              │ Sparse Retriever │         │
│  │                  │              │                  │         │
│  │ • Qdrant         │              │ • BM25Okapi      │         │
│  │ • all-MiniLM-L6  │              │ • Token matching │         │
│  │ • 384 dims       │              │ • Exact keywords │         │
│  │ • Cosine sim     │              │                  │         │
│  └────────┬─────────┘              └────────┬─────────┘         │
│           │ k=20                            │ k=20               │
│           └──────────────┬──────────────────┘                    │
│                          v                                       │
│           ┌──────────────────────────┐                          │
│           │  RRF Fusion (k=60)       │                          │
│           │  Weighted rank merging   │                          │
│           └──────────┬───────────────┘                          │
│                      │ k=20 candidates                           │
└──────────────────────┼───────────────────────────────────────────┘
                       │
                       v
┌─────────────────────────────────────────────────────────────────┐
│                   FILTERING STAGE                                 │
│                                                                   │
│  ┌────────────────────────────────────────────────────────┐     │
│  │ _filter_outdated()                                     │     │
│  │ Drop all doc_type=="outdated" chunks                   │     │
│  └───────────────────────┬────────────────────────────────┘     │
│                          │                                       │
│  ┌────────────────────────────────────────────────────────┐     │
│  │ _prefer_heading_chunks()                               │     │
│  │ Keep semantic sections over arbitrary windows          │     │
│  └───────────────────────┬────────────────────────────────┘     │
└──────────────────────────┼───────────────────────────────────────┘
                           │
                           v
┌─────────────────────────────────────────────────────────────────┐
│                   RERANKING STAGE                                 │
│                                                                   │
│           ┌──────────────────────────────────┐                  │
│           │  Cross-Encoder Reranker          │                  │
│           │  ms-marco-MiniLM-L-6-v2          │                  │
│           │  Query-document interaction      │                  │
│           └──────────┬───────────────────────┘                  │
│                      │ k=5 final chunks                          │
└──────────────────────┼───────────────────────────────────────────┘
                       │
                       v
┌─────────────────────────────────────────────────────────────────┐
│                  CONFIDENCE GATE                                  │
│                                                                   │
│  retrieval_score = sigmoid(best_ce_score)                        │
│                                                                   │
│  ┌──────────────┐                        ┌──────────────┐       │
│  │ score < 0.45 │───────────────────────>│   FALLBACK   │       │
│  └──────────────┘                        │   RESPONSE   │       │
│                                          └──────────────┘       │
│  ┌──────────────┐                                               │
│  │ score >= 0.45│───────────┐                                   │
│  └──────────────┘           │                                   │
└────────────────────────────┼───────────────────────────────────┘
                              │
                              v
┌─────────────────────────────────────────────────────────────────┐
│                   GENERATION STAGE                                │
│                                                                   │
│           ┌──────────────────────────────────┐                  │
│           │  Llama 3.3 70B (via Groq)        │                  │
│           │  temperature=0.1                 │                  │
│           │  max_tokens=1024                 │                  │
│           │  System prompt with strict rules │                  │
│           └──────────┬───────────────────────┘                  │
│                      │ Generated answer                          │
└──────────────────────┼───────────────────────────────────────────┘
                       │
                       v
┌─────────────────────────────────────────────────────────────────┐
│                  VERIFICATION STAGE                               │
│                                                                   │
│  ┌────────────────────────────────────────────────────────┐     │
│  │ CitationVerifier                                       │     │
│  │ • Parse [chunk_id] citations from answer              │     │
│  │ • Verify each cited chunk actually exists             │     │
│  │ • Compute citation support rate                       │     │
│  └───────────────────────┬────────────────────────────────┘     │
│                          │                                       │
│  ┌────────────────────────────────────────────────────────┐     │
│  │ ConfidenceScorer                                       │     │
│  │ • 35% retrieval quality (CE scores)                   │     │
│  │ • 40% citation support (verified citations)           │     │
│  │ • 25% answer completeness (length, keywords)          │     │
│  └───────────────────────┬────────────────────────────────┘     │
└──────────────────────────┼───────────────────────────────────────┘
                           │
                           v
┌─────────────────────────────────────────────────────────────────┐
│                     RESPONSE CONTRACT                             │
│                                                                   │
│  AnswerResponse (Pydantic)                                        │
│  {                                                                │
│    answer: str,                                                   │
│    citations: List[Citation],                                     │
│    confidence: float,                                             │
│    confidence_breakdown: ConfidenceBreakdown,                     │
│    unverified: Optional[str]                                      │
│  }                                                                │
│                                                                   │
│  Validation: citations OR unverified must be set                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## Data Flow

### Ingestion Pipeline

```
FastAPI Docs (web)
    │
    v
scrape_corpus.py
    │ Fetch HTML pages (43 pages)
    │ Include 5 outdated pages (v0.68.0)
    │ Tag with metadata (doc_type, last_updated)
    v
corpus/ (raw HTML)
    │
    v
normalise.py (BeautifulSoup)
    │ Remove navigation, footers, scripts
    │ Extract main content with CSS selectors
    v
corpus_clean/ (cleaned HTML)
    │
    v
chunker.py
    │ Strategy 1: Heading-based (semantic sections)
    │ Strategy 2: Fixed-size (512 tokens, 128 overlap)
    │ Merge metadata from scraper
    v
chunks/ (JSONL files)
    │ chunks_heading.jsonl
    │ chunks_fixed.jsonl
    │ chunks_all.jsonl (~2000 chunks)
    v
indexer.py
    │ Encode with all-MiniLM-L6-v2 (384 dims)
    │ Build Qdrant collection (cosine similarity)
    │ Build BM25 index (Okapi algorithm)
    v
indexes/
    ├─ qdrant/ (~150 MB)
    ├─ bm25.pkl (~50 MB)
    └─ metadata.json
```

### Query Pipeline

```
User question
    │
    ├──> DenseRetriever.query(q, k=20)
    │       │ Encode question → 384-dim vector
    │       │ Qdrant similarity search
    │       └──> 20 results with cosine scores
    │
    └──> SparseRetriever.query(q, k=20)
            │ Tokenize question → [tokens]
            │ BM25 scoring
            └──> 20 results with BM25 scores
    │
    v
RRFFuser.fuse(dense, sparse, k=20)
    │ For each chunk: score = Σ weight/(k+rank)
    │ k=60 (RRF constant)
    │ Merge by chunk_id
    └──> 20 fused candidates
    │
    v
_filter_outdated(candidates)
    │ Drop doc_type=="outdated"
    └──> Filtered candidates
    │
    v
CrossEncoderReranker.rerank(q, candidates, k=5)
    │ Score each (query, chunk) pair
    │ Sort by CE score
    └──> Top 5 chunks
    │
    v
compute_retrieval_score(top5)
    │ best_score = max(ce_scores)
    │ retrieval_score = sigmoid(best_score)
    └──> float in [0, 1]
    │
    v
if score < 0.45:
    build_fallback_response()
    │ Show closest sections found
    │ Explain why confidence is low
    └──> AnswerResponse(unverified="Retrieval confidence too low")
else:
    generate(question, chunks)
    │ Build prompt with system rules + chunks
    │ Call Groq API (Llama 3.3 70B, temp=0.1)
    └──> answer text
    │
    v
CitationVerifier.verify(answer)
    │ Regex: \[(chunk_[a-z0-9_]+)\]
    │ Check each cited chunk exists
    │ support_rate = verified / total
    └──> (citations, support_rate)
    │
    v
compute_confidence(question, answer, chunks, citations, support_rate)
    │ retrieval = compute_retrieval_score(chunks)
    │ citation = support_rate
    │ completeness = f(length, keywords, citations)
    │ confidence = 0.35*retrieval + 0.40*citation + 0.25*completeness
    └──> (confidence, breakdown)
    │
    v
AnswerResponse(
    answer=answer,
    citations=citations,
    confidence=confidence,
    confidence_breakdown=breakdown
)
```

---

## Component Details

### Models

| Component | Model | Size | Purpose |
|-----------|-------|------|---------|
| Embedding | all-MiniLM-L6-v2 | 22M params, 384 dims | Query & document encoding |
| Reranking | ms-marco-MiniLM-L-6-v2 | 22M params | Precision ranking |
| Generation | Llama 3.3 70B | 70B params | Answer generation |

### Storage

| Store | Technology | Size | Contents |
|-------|-----------|------|----------|
| Vectors | Qdrant (local) | ~150 MB | 2000+ chunk embeddings |
| Sparse | BM25 pickle | ~50 MB | Tokenized corpus + IDF |
| Metadata | JSON | ~2 MB | Source URLs, doc types, sections |

### Algorithms

| Stage | Algorithm | Purpose |
|-------|-----------|---------|
| Fusion | Reciprocal Rank Fusion | Merge dense + sparse results |
| Scoring | Sigmoid transform | Normalize CE scores to [0,1] |
| Confidence | Weighted average | Combine 3 independent signals |

---

## Key Design Decisions

### Why Hybrid Retrieval?
- **Dense alone:** Misses exact API names (out-of-vocabulary tokens)
- **Sparse alone:** Misses semantic paraphrases
- **Hybrid:** Best of both — catches "how to raise error" AND "HTTPException"

### Why Two-Stage Ranking?
- **Bi-encoder (fast):** Encodes query & docs separately → 20 candidates in 200ms
- **Cross-encoder (precise):** Sees query+doc together → accurate top-5

### Why Confidence Gate?
- **Problem:** Poor retrieval → LLM hallucinates
- **Solution:** Refuse to generate if retrieval_score < 0.45
- **Result:** False answer rate drops from ~20% to <5%

### Why Citation Verification?
- **Problem:** LLM might cite non-existent chunks
- **Solution:** Regex parse + existence check
- **Result:** Hallucinated citations detectable and flagged

### Why Outdated Filtering?
- **Problem:** Old docs (v0.68.0) contain deprecated patterns
- **Solution:** Tag + filter before generation
- **Benefit:** Also serves as stress test (outdated_leak_rate metric)

---

## Performance Characteristics

| Metric | Value | Notes |
|--------|-------|-------|
| Retrieval latency | ~200ms | Dense + sparse + fusion |
| Reranking latency | ~50ms | 20 candidates → 5 final |
| Generation latency | ~1-2s | Depends on answer length |
| Total latency | ~2-3s | End-to-end cold query |
| Embedding size | 384 dims | All-MiniLM-L6-v2 |
| Index size | ~200 MB | Qdrant + BM25 + metadata |
| Corpus size | 43 pages | ~2000 chunks |
| Citation accuracy | >90% | On answerable questions |
| Refusal precision | >85% | On no-answer questions |

---

## Failure Modes & Mitigations

| Failure | Mitigation |
|---------|------------|
| Poor retrieval | Confidence gate refuses generation |
| Outdated docs | Pre-generation filtering + prompt rules |
| Hallucinated citations | Post-generation verification |
| Ambiguous questions | Returns multiple relevant sections |
| Out-of-scope questions | Fallback response with explanation |
| API rate limits | Groq free tier (30 req/min) |
| Stale indexes | Manual re-scrape (future: scheduled job) |

---

This architecture prioritizes **reliability over speed** and **verifiability over completeness**.
