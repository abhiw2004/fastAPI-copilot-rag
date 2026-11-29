"""
healthcheck.py  --  Verify all components are working before deployment.

Run this before pushing to GitHub to catch issues early.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

def check_imports():
    """Test that all dependencies are installed."""
    print("✓ Checking imports...")
    try:
        import streamlit
        import qdrant_client
        import sentence_transformers
        import groq
        import rank_bm25
        import requests
        import markdown
        import pydantic
        from bs4 import BeautifulSoup  # beautifulsoup4 package, imported as bs4
        from dotenv import load_dotenv
        print("  ✅ All dependencies installed")
        return True
    except ImportError as e:
        print(f"  ❌ Missing dependency: {e}")
        print("  Run: pip install -r requirements.txt")
        return False


def check_indexes():
    """Check if indexes exist."""
    print("\n✓ Checking indexes...")
    index_dir = Path("indexes")
    qdrant_dir = index_dir / "qdrant"
    bm25_path = index_dir / "bm25.pkl"
    
    if not qdrant_dir.exists():
        print("  ⚠️  Qdrant index not found")
        print("  Run: python -m ingestion.ingest --source corpus/ --rebuild")
        return False
    
    if not bm25_path.exists():
        print("  ⚠️  BM25 index not found")
        print("  Run: python -m ingestion.ingest --source corpus/ --rebuild")
        return False
    
    print("  ✅ Indexes found")
    return True


def check_api_key():
    """Check if Groq API key is set."""
    print("\n✓ Checking API key...")
    import os
    from dotenv import load_dotenv
    
    load_dotenv()
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    
    if not api_key:
        print("  ⚠️  GROQ_API_KEY not found in .env")
        print("  Add to .env: GROQ_API_KEY=gsk_your_key_here")
        return False
    
    if not api_key.startswith("gsk_"):
        print("  ⚠️  API key format looks incorrect (should start with 'gsk_')")
        return False
    
    print("  ✅ API key found")
    return True


def check_retrieval():
    """Test retrieval components."""
    print("\n✓ Testing retrieval...")
    try:
        from retrieval.retriever import DenseRetriever, SparseRetriever
        
        dense = DenseRetriever()
        sparse = SparseRetriever()
        
        # Quick test query
        d_hits = dense.query("test", k=1)
        s_hits = sparse.query("test", k=1)
        
        if not d_hits:
            print("  ⚠️  Dense retrieval returned no results")
            return False
        
        if not s_hits:
            print("  ⚠️  Sparse retrieval returned no results")
            return False
        
        print("  ✅ Retrieval working")
        return True
    except Exception as e:
        print(f"  ❌ Retrieval failed: {e}")
        return False


def check_files():
    """Check required files exist."""
    print("\n✓ Checking required files...")
    required = [
        "app.py",
        "requirements.txt",
        "README.md",
        "DEPLOYMENT.md",
        ".gitignore",
        ".streamlit/config.toml",
        "evaluation/dashboard.py",
        "generation/llm.py",
        "retrieval/retriever.py",
    ]
    
    all_exist = True
    for file_path in required:
        path = Path(file_path)
        if not path.exists():
            print(f"  ❌ Missing: {file_path}")
            all_exist = False
    
    if all_exist:
        print("  ✅ All required files present")
    
    return all_exist


def check_gitignore():
    """Verify sensitive files are gitignored."""
    print("\n✓ Checking .gitignore...")
    gitignore = Path(".gitignore").read_text()
    
    issues = []
    if ".env" not in gitignore:
        issues.append(".env should be gitignored")
    if "indexes/" not in gitignore:
        issues.append("indexes/ should be gitignored (too large)")
    
    if issues:
        print("  ⚠️  Issues found:")
        for issue in issues:
            print(f"      - {issue}")
        return False
    
    print("  ✅ .gitignore looks good")
    return True


def main():
    print("=" * 60)
    print("  FASTAPI RAG COPILOT - HEALTH CHECK")
    print("=" * 60)
    
    checks = [
        check_imports(),
        check_files(),
        check_gitignore(),
        check_api_key(),
        check_indexes(),
        check_retrieval(),
    ]
    
    print("\n" + "=" * 60)
    if all(checks):
        print("  ✅ ALL CHECKS PASSED - Ready for deployment!")
    else:
        print("  ⚠️  SOME CHECKS FAILED - Fix issues before deploying")
        sys.exit(1)
    print("=" * 60)


if __name__ == "__main__":
    main()
