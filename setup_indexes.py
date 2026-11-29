"""
setup_indexes.py  --  Rebuild indexes on first deployment if they don't exist.

This script is called automatically by Streamlit Cloud on first run.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

def setup():
    """Check if indexes exist, rebuild if missing."""
    index_dir = Path("indexes")
    qdrant_dir = index_dir / "qdrant"
    bm25_path = index_dir / "bm25.pkl"
    
    # Check if indexes already exist
    if qdrant_dir.exists() and bm25_path.exists():
        print("✅ Indexes found. Skipping rebuild.")
        return
    
    print("⚠️ Indexes not found. Rebuilding from corpus...")
    print("This will take a few minutes on first deployment.")
    
    # Run ingestion pipeline
    from ingestion.ingest import main as ingest_main
    import argparse
    
    # Mock args for ingestion
    sys.argv = [
        "ingest.py",
        "--source", "corpus",
        "--clean-dir", "corpus_clean",
        "--chunks-dir", "chunks",
        "--index-dir", "indexes",
        "--rebuild"
    ]
    
    try:
        ingest_main()
        print("✅ Indexes built successfully!")
    except Exception as e:
        print(f"❌ Index build failed: {e}")
        print("Note: If corpus/ directory is missing, indexes cannot be built.")
        print("You may need to upload pre-built indexes or reduce the corpus size.")
        raise

if __name__ == "__main__":
    setup()
