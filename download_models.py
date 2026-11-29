"""
download_models.py - Pre-download all models before running the app.

Run this once to download models with progress tracking.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

print("=" * 60)
print("  DOWNLOADING MODELS")
print("=" * 60)

print("\n1/2 Downloading embedding model (all-MiniLM-L6-v2)...")
print("    Size: ~90 MB")
try:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    print("    ✅ Embedding model downloaded")
except Exception as e:
    print(f"    ❌ Failed: {e}")
    sys.exit(1)

print("\n2/2 Downloading reranker model (ms-marco-MiniLM-L-6-v2)...")
print("    Size: ~90 MB")
try:
    from sentence_transformers import CrossEncoder
    model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    print("    ✅ Reranker model downloaded")
except Exception as e:
    print(f"    ❌ Failed: {e}")
    sys.exit(1)

print("\n" + "=" * 60)
print("  ✅ ALL MODELS DOWNLOADED")
print("=" * 60)
print("\nYou can now run: streamlit run app.py")
