"""
dashboard.py  --  Streamlit dashboard for inspecting RAG pipeline outputs.

Shows:
  - Question and generated answer
  - Retrieved chunks with scores
  - Citation verdicts (supported / unsupported)
  - Confidence breakdown
  - Toggle to compare dense-only vs hybrid (dense+sparse) retrieval

Run
---
  streamlit run evaluation/dashboard.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

# Check indexes exist before importing other modules
index_dir = Path(__file__).resolve().parent.parent / "indexes"
if not (index_dir / "qdrant").exists() or not (index_dir / "bm25.pkl").exists():
    st.error("❌ Indexes not found. Building indexes on first run...")
    st.info("This will take 2-3 minutes. Please wait...")
    with st.spinner("Building indexes..."):
        import setup_indexes
        try:
            setup_indexes.setup()
            st.success("✅ Indexes built! Please refresh the page.")
            st.stop()
        except Exception as e:
            st.error(f"Failed to build indexes: {e}")
            st.warning("Please contact the developer or check the logs.")
            st.stop()

from generation.confidence import compute_retrieval_score
from generation.fallback import should_fallback
from generation.verifier import CitationVerifier
from retrieval.fusion import RRFFuser
from retrieval.reranker import CrossEncoderReranker, RankedResult
from retrieval.retriever import DenseRetriever, SparseRetriever


@st.cache_resource
def load_dense():
    """Load dense retriever with error handling."""
    try:
        with st.spinner("Loading embedding model (first time: ~100MB download)..."):
            return DenseRetriever()
    except Exception as e:
        st.error(f"Failed to load dense retriever: {e}")
        st.stop()


@st.cache_resource
def load_sparse():
    """Load sparse retriever with error handling."""
    try:
        return SparseRetriever()
    except Exception as e:
        st.error(f"Failed to load sparse retriever: {e}")
        st.stop()


@st.cache_resource
def load_reranker():
    """Load cross-encoder reranker with error handling."""
    try:
        with st.spinner("Loading reranker model (first time: ~90MB download)..."):
            return CrossEncoderReranker()
    except Exception as e:
        st.error(f"Failed to load reranker: {e}")
        st.stop()


def run_pipeline(question: str, mode: str, k_retrieve: int, k_rerank: int) -> dict:
    dense    = load_dense()
    sparse   = load_sparse()
    reranker = load_reranker()
    fuser    = RRFFuser()

    d_hits = dense.query(question, k=k_retrieve)

    if mode == "hybrid":
        s_hits     = sparse.query(question, k=k_retrieve)
        fused      = fuser.fuse(d_hits, s_hits, k=k_retrieve)
    else:
        from retrieval.fusion import FusedResult
        fused = [
            FusedResult(
                chunk_id=r.chunk_id, rrf_score=r.score, text=r.text,
                source_url=r.source_url, doc_type=r.doc_type, strategy=r.strategy,
                section=r.section, section_path=r.section_path,
                sources=["dense"], dense_rank=i + 1, dense_score=r.score,
            )
            for i, r in enumerate(d_hits[:k_retrieve])
        ]

    fused_filtered = [c for c in fused if c.doc_type != "outdated"] or fused
    candidates = reranker.rerank(question, fused_filtered, k=k_rerank)

    retrieval_score = compute_retrieval_score(candidates)
    fallback        = should_fallback(retrieval_score)

    chunks_by_id = {c.chunk_id: c for c in candidates}
    verifier     = CitationVerifier(chunks_by_id)

    return {
        "candidates":      candidates,
        "retrieval_score": retrieval_score,
        "fallback":        fallback,
        "chunks_by_id":    chunks_by_id,
        "verifier":        verifier,
    }


def main():
    st.set_page_config(
        page_title="FastAPI Documentation Assistant",
        page_icon="🚀",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("🚀 FastAPI Documentation Assistant")
    st.markdown("""
    Ask questions about FastAPI in plain English. The system searches the official documentation 
    using hybrid retrieval (semantic + keyword), and generates answers with verifiable citations.
    """)
    
    # Sidebar with project info
    with st.sidebar:
        st.header("About")
        st.markdown("""
        This is a **Retrieval-Augmented Generation (RAG)** system built on the FastAPI documentation.
        
        **How it works:**
        1. 🔍 **Dense + Sparse Retrieval** — combines semantic search (vectors) with keyword matching (BM25)
        2. 🎯 **Cross-Encoder Reranking** — reranks candidates for precision
        3. 🛡️ **Confidence Gating** — refuses to answer when retrieval quality is too low
        4. 🤖 **LLM Generation** — GPT-OSS-20B generates answers with citations
        5. ✅ **Citation Verification** — every claim is linked to source chunks
        
        **Tech Stack:**
        - Embeddings: `all-MiniLM-L6-v2`
        - Reranker: `ms-marco-MiniLM-L-6-v2`
        - LLM: GPT-OSS-20B (via Groq)
        - Vector DB: Qdrant
        - Sparse: BM25Okapi
        """)
        
        st.divider()
        st.header("Settings")
        mode = st.radio("Retrieval mode", ["Hybrid (recommended)", "Dense only"], index=0)
        k_retrieve = st.slider("Candidates per retriever", 5, 40, 20)
        k_rerank = st.slider("Final chunks after reranking", 3, 10, 5)
        
        mode_key = "hybrid" if "Hybrid" in mode else "dense_only"
    
    return mode_key, k_retrieve, k_rerank

def main():
    st.set_page_config(
        page_title="FastAPI Documentation Assistant",
        page_icon="🚀",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("🚀 FastAPI Documentation Assistant")
    st.markdown("""
    Ask questions about FastAPI in plain English. The system searches the official documentation 
    using hybrid retrieval (semantic + keyword), and generates answers with verifiable citations.
    """)
    
    # Sidebar with project info
    with st.sidebar:
        st.header("About")
        st.markdown("""
        This is a **Retrieval-Augmented Generation (RAG)** system built on the FastAPI documentation.
        
        **How it works:**
        1. 🔍 **Dense + Sparse Retrieval** — combines semantic search (vectors) with keyword matching (BM25)
        2. 🎯 **Cross-Encoder Reranking** — reranks candidates for precision
        3. 🛡️ **Confidence Gating** — refuses to answer when retrieval quality is too low
        4. 🤖 **LLM Generation** — GPT-OSS-20B generates answers with citations
        5. ✅ **Citation Verification** — every claim is linked to source chunks
        
        **Tech Stack:**
        - Embeddings: `all-MiniLM-L6-v2`
        - Reranker: `ms-marco-MiniLM-L-6-v2`
        - LLM: GPT-OSS-20B (via Groq)
        - Vector DB: Qdrant
        - Sparse: BM25Okapi
        """)
        
        st.divider()
        st.header("Settings")
        mode = st.radio("Retrieval mode", ["Hybrid (recommended)", "Dense only"], index=0)
        k_retrieve = st.slider("Candidates per retriever", 5, 40, 20)
        k_rerank = st.slider("Final chunks after reranking", 3, 10, 5)
        
        mode_key = "hybrid" if "Hybrid" in mode else "dense_only"

    col_left, col_right = st.columns([2, 1])

    with col_left:
        question = st.text_input(
            "Ask a question about FastAPI",
            placeholder="How do I add OAuth2 JWT authentication?",
            help="Try questions like: 'How do I handle errors?', 'What is dependency injection?', 'How do I add CORS middleware?'"
        )

    if not question:
        st.info("👆 Enter a question above to get started. Try asking about OAuth2, error handling, middleware, or dependencies.")
        
        # Example questions
        st.subheader("Example Questions")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            **Simple Lookups:**
            - How do I create a basic GET endpoint?
            - What is HTTPException?
            - How do I add CORS middleware?
            - How do I read custom headers?
            """)
        with col2:
            st.markdown("""
            **Complex Topics:**
            - How do I implement OAuth2 with JWT tokens?
            - How do I structure a larger application?
            - How do I override dependencies in tests?
            - How do I use SQL databases with FastAPI?
            """)
        return

    mode_key = "hybrid" if "Hybrid" in mode else "dense_only"
    result   = run_pipeline(question, mode_key, k_retrieve, k_rerank)

    candidates      = result["candidates"]
    retrieval_score = result["retrieval_score"]
    fallback        = result["fallback"]

    st.divider()

    col_a, col_b, col_c = st.columns(3)
    col_a.metric("📊 Retrieval Score", f"{retrieval_score:.3f}", help="Higher is better. Threshold = 0.45")
    col_b.metric("📄 Chunks Retrieved", len(candidates))
    col_c.metric("🛡️ Confidence Gate", "⚠️ Below threshold" if fallback else "✅ Passed", help="If below threshold, fallback response is shown")

    st.subheader("📚 Retrieved Documentation Chunks")
    for i, c in enumerate(candidates, 1):
        with st.expander(f"{i}. [{c.doc_type}] {c.section[:60]}  (ce={c.ce_score:.3f}, delta={c.rank_delta:+d})"):
            st.caption(c.source_url)
            st.text(c.text[:500] if c.text else "(no text)")
            st.json({
                "chunk_id":   c.chunk_id,
                "ce_score":   c.ce_score,
                "rrf_score":  c.rrf_score,
                "rrf_rank":   c.rrf_rank,
                "ce_rank":    c.ce_rank,
                "rank_delta": c.rank_delta,
                "strategy":   c.strategy,
                "sources":    c.sources,
            })

    st.divider()
    st.subheader("🤖 Generated Answer")

    if fallback:
        from generation.fallback import build_fallback_response
        response = build_fallback_response(question, candidates, retrieval_score)
        st.warning("⚠️ **Retrieval confidence too low.** The system is refusing to generate an answer to avoid hallucination.")
        st.markdown("**Fallback Response:**")
        st.markdown(response.answer)
        
        with st.expander("📊 Why did it refuse?"):
            st.write(f"**Retrieval score:** {retrieval_score:.3f} (threshold: 0.45)")
            st.write(f"**Explanation:** {response.unverified}")
    else:
        if st.button("🚀 Generate Answer with LLM", type="primary", use_container_width=True):
            try:
                with st.spinner("Generating answer with GPT-OSS-20B..."):
                    from generation.llm import generate
                    from generation.confidence import compute_confidence

                    answer = generate(question, candidates)

                st.markdown("### Answer")
                st.markdown(answer)

                st.divider()
                st.subheader("✅ Citation Verification")

                verifier = result["verifier"]
                citations, support_rate = verifier.verify(answer)

                col_x, col_y = st.columns(2)
                col_x.metric("📎 Support Rate", f"{support_rate:.1%}", help="Percentage of citations that are verifiable")
                col_y.metric("🔗 Citations Found", len(citations))

                for c in citations:
                    status = "✅ supported" if c.supports_claim else "❌ unsupported"
                    st.text(f"  {status}  |  {c.chunk_id}  |  {c.source}")

                st.divider()
                st.subheader("📊 Confidence Breakdown")

                confidence, breakdown = compute_confidence(
                    question=question,
                    answer=answer,
                    top_chunks=candidates,
                    citations=citations,
                    support_rate=support_rate,
                )

                col_m, col_n, col_o, col_p = st.columns(4)
                col_m.metric("🎯 Final Confidence", f"{confidence:.3f}")
                col_n.metric("📊 Retrieval (35%)", f"{breakdown.retrieval_score:.3f}")
                col_o.metric("📎 Citation (40%)", f"{breakdown.citation_support_rate:.1%}")
                col_p.metric("✍️ Completeness (25%)", f"{breakdown.answer_completeness:.3f}")
                
                st.caption("Confidence = 0.35×retrieval + 0.40×citation + 0.25×completeness")
                
            except Exception as e:
                st.error(f"❌ Error generating answer: {e}")
                st.info("This might be due to API rate limits. Please try again in a moment.")
                if "GROQ_API_KEY" in str(e):
                    st.warning("⚠️ Groq API key issue detected. Please check your configuration.")

    # Optional: Advanced comparison view
    with st.expander("🔬 Advanced: Compare Retrieval Strategies"):
        if mode == "Hybrid (recommended)":
            dense_result = run_pipeline(question, "dense_only", k_retrieve, k_rerank)
            dense_score  = dense_result["retrieval_score"]
            
            col1, col2 = st.columns(2)
            col1.metric("Hybrid Score", f"{retrieval_score:.3f}")
            col2.metric("Dense-Only Score", f"{dense_score:.3f}")
            
            st.write("**Top chunks from Dense-only:**")
            for i, c in enumerate(dense_result["candidates"][:3], 1):
                st.text(f"  {i}. ce={c.ce_score:.3f}  [{c.doc_type}]  {c.section[:50]}")

    # Footer
    st.divider()
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 20px;'>
        <p>Built with Qdrant, BM25, GPT-OSS-20B, and Streamlit</p>
        <p>
            <a href='https://github.com/yourusername/fastapi-rag-copilot' target='_blank'>View Source on GitHub</a> • 
            <a href='https://github.com/yourusername' target='_blank'>More Projects</a>
        </p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
