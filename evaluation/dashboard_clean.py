"""
dashboard_clean.py - Clean, professional UI for FastAPI RAG Copilot
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

# Check indexes exist
index_dir = Path(__file__).resolve().parent.parent / "indexes"
if not (index_dir / "qdrant").exists() or not (index_dir / "bm25.pkl").exists():
    st.error("❌ Indexes not found. Building indexes...")
    st.info("This will take 2-3 minutes. Please wait...")
    with st.spinner("Building indexes..."):
        import setup_indexes
        try:
            setup_indexes.setup()
            st.success("✅ Indexes built! Please refresh the page.")
            st.stop()
        except Exception as e:
            st.error(f"Failed to build indexes: {e}")
            st.stop()

from generation.confidence import compute_retrieval_score
from generation.fallback import should_fallback
from generation.verifier import CitationVerifier
from retrieval.fusion import RRFFuser
from retrieval.reranker import CrossEncoderReranker
from retrieval.retriever import DenseRetriever, SparseRetriever


@st.cache_resource
def load_retrievers():
    """Load all retrieval components."""
    with st.spinner("Loading models..."):
        return DenseRetriever(), SparseRetriever(), RRFFuser(), CrossEncoderReranker()


def run_pipeline(question: str, mode: str, k_retrieve: int, k_rerank: int):
    dense, sparse, fuser, reranker = load_retrievers()
    
    d_hits = dense.query(question, k=k_retrieve)
    
    if mode == "hybrid":
        s_hits = sparse.query(question, k=k_retrieve)
        fused = fuser.fuse(d_hits, s_hits, k=k_retrieve)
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
    
    return {
        "candidates": candidates,
        "retrieval_score": retrieval_score,
        "fallback": should_fallback(retrieval_score),
    }


def main():
    st.set_page_config(
        page_title="FastAPI Documentation Assistant",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="collapsed"
    )
    
    # Custom CSS for mobile optimization
    st.markdown("""
        <style>
        /* Mobile-friendly adjustments */
        @media (max-width: 768px) {
            .stMetric {
                font-size: 0.9rem;
            }
            .stButton button {
                font-size: 1rem;
                padding: 0.5rem 1rem;
            }
            h1 {
                font-size: 1.5rem;
            }
            h3 {
                font-size: 1.2rem;
            }
        }
        /* Cleaner metric display */
        [data-testid="stMetricValue"] {
            font-size: 1.5rem;
        }
        </style>
    """, unsafe_allow_html=True)
    
    # Header
    st.title("FastAPI Documentation Assistant")
    st.markdown("Get accurate answers from FastAPI documentation with verified citations.")
    
    # Sidebar
    with st.sidebar:
        st.header("Settings")
        mode = st.selectbox(
            "Retrieval Strategy",
            ["Hybrid", "Dense Only"],
            help="Hybrid combines semantic + keyword search"
        )
        
        with st.expander("Advanced"):
            k_retrieve = st.slider("Candidates", 10, 40, 20)
            k_rerank = st.slider("Final results", 3, 10, 5)
        
        st.divider()
        st.caption("**Tech Stack:** Qdrant • BM25 • GPT-OSS-20B")
        
        mode_key = "hybrid" if mode == "Hybrid" else "dense_only"
    
    # Main input
    question = st.text_input(
        "Your Question",
        placeholder="How do I add OAuth2 authentication?",
        label_visibility="collapsed"
    )
    
    if not question:
        st.info("💡 **Example questions:** How do I handle errors? • What is dependency injection? • How do I add CORS middleware?")
        return
    
    # Run pipeline
    with st.spinner("Searching documentation..."):
        result = run_pipeline(question, mode_key, k_retrieve, k_rerank)
    
    candidates = result["candidates"]
    retrieval_score = result["retrieval_score"]
    fallback = result["fallback"]
    
    # Metrics
    col1, col2, col3 = st.columns(3)
    col1.metric("Retrieval Score", f"{retrieval_score:.2f}")
    col2.metric("Chunks Found", len(candidates))
    col3.metric("Status", "Ready" if not fallback else "Low Confidence")
    
    st.divider()
    
    # Generate answer
    if fallback:
        from generation.fallback import build_fallback_response
        response = build_fallback_response(question, candidates, retrieval_score)
        st.warning("⚠️ **Low confidence** - showing closest documentation sections instead")
        st.markdown(response.answer)
    else:
        if st.button("Generate Answer", type="primary", use_container_width=True):
            try:
                with st.spinner("Generating answer..."):
                    from generation.llm import generate
                    from generation.confidence import compute_confidence
                    
                    answer = generate(question, candidates)
                
                # Display answer
                st.markdown("### Answer")
                st.markdown(answer)
                
                # Verify citations
                chunks_by_id = {c.chunk_id: c for c in candidates}
                verifier = CitationVerifier(chunks_by_id)
                citations, support_rate = verifier.verify(answer)
                
                # Compute confidence
                confidence, breakdown = compute_confidence(
                    question=question,
                    answer=answer,
                    top_chunks=candidates,
                    citations=citations,
                    support_rate=support_rate,
                )
                
                # Show metrics
                st.divider()
                col_a, col_b, col_c, col_d = st.columns(4)
                col_a.metric("Confidence", f"{confidence:.2f}")
                col_b.metric("Citations", len(citations))
                col_c.metric("Support Rate", f"{support_rate:.0%}")
                col_d.metric("Retrieval", f"{breakdown.retrieval_score:.2f}")
                
                # Show citations
                with st.expander("View Citations"):
                    for c in citations:
                        status = "✅" if c.supports_claim else "❌"
                        st.caption(f"{status} `{c.chunk_id}` - {c.source}")
                
            except Exception as e:
                st.error(f"Error: {e}")
                if "API" in str(e):
                    st.info("Check your GROQ_API_KEY configuration")
    
    # Show retrieved chunks
    with st.expander(f"View Retrieved Chunks ({len(candidates)})"):
        for i, c in enumerate(candidates, 1):
            st.markdown(f"**{i}. {c.section}** (score: {c.ce_score:.3f})")
            st.caption(c.source_url)
            st.text(c.text[:300] + "..." if len(c.text) > 300 else c.text)
            st.divider()


if __name__ == "__main__":
    main()
