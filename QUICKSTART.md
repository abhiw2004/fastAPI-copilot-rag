# Quick Start Guide

## Local Testing Before Deployment

### 1. Test that everything works locally

```bash
# Activate your virtual environment
venv\Scripts\activate   # Windows

# Test the dashboard
streamlit run app.py
```

Visit http://localhost:8501 and try these test questions:
- "How do I add CORS middleware?"
- "What is HTTPException?"
- "How do I implement OAuth2 with JWT tokens?"

### 2. Verify all components

```bash
# Test retrieval only
python -m retrieval.retriever "How do I add OAuth2?"

# Test full pipeline with LLM
python -m generation.llm "How do I add CORS middleware?" --k 5

# Run evaluation (optional, takes ~2 min)
python eval.py --strategy hybrid
```

### 3. Check your files before pushing

**Must have:**
- ✅ `app.py` (entry point)
- ✅ `.streamlit/config.toml` (theme)
- ✅ `.streamlit/secrets.toml.example` (template)
- ✅ `requirements.txt` (dependencies)
- ✅ `DEPLOYMENT.md` (instructions)
- ✅ `.gitignore` (includes `.env` and `indexes/`)

**Should NOT push:**
- ❌ `.env` (contains your API key)
- ❌ `indexes/` (too large, will rebuild)
- ❌ `.streamlit/secrets.toml` (local secrets)

Verify with:
```bash
git status
```

### 4. Prepare for deployment

Option A: Keep corpus, let indexes rebuild
```bash
# Remove corpus from .gitignore
# Edit .gitignore and delete the line: corpus/
# This allows Streamlit to rebuild indexes on first run
```

Option B: Remove corpus, upload pre-built indexes separately
```bash
# Keep corpus in .gitignore
# Compress indexes
tar -czf indexes.tar.gz indexes/

# Upload to GitHub Releases or external storage
# Update setup_indexes.py to download and extract
```

### 5. Test with Streamlit secrets (simulating deployment)

Create `.streamlit/secrets.toml`:
```toml
GROQ_API_KEY = "gsk_your_key_here"
```

Then test:
```bash
streamlit run app.py
```

The app should load your API key from secrets instead of `.env`.

### 6. Ready to deploy!

Follow [DEPLOYMENT.md](DEPLOYMENT.md) for Streamlit Cloud deployment.

---

## Troubleshooting

**"No module named 'qdrant_client'"**
- Run: `pip install -r requirements.txt`

**"GROQ_API_KEY not set"**
- Check `.env` file exists
- Or create `.streamlit/secrets.toml` with your key

**"Indexes not found"**
- Run: `python -m ingestion.ingest --source corpus/ --rebuild`
- This creates `indexes/` folder

**Dashboard won't load**
- Check if port 8501 is already in use
- Try: `streamlit run app.py --server.port 8502`

**"ModuleNotFoundError: No module named 'generation'"**
- Make sure you're running from the project root
- The `sys.path.insert()` in `app.py` handles this

---

## Performance Tips

Before deployment, consider:

1. **Reduce corpus size** (faster cold starts)
   - Edit `ingestion/scrape_corpus.py`
   - Keep only 20-30 most important pages
   - Re-run ingestion

2. **Cache more aggressively**
   - Add `@st.cache_data` to query results
   - Cache LLM responses (careful: might serve stale answers)

3. **Add rate limiting**
   - Groq free tier: 30 requests/minute
   - Add warning after N queries per session

4. **Optimize model loading**
   - Models are already cached with `@st.cache_resource`
   - First load takes ~10s, then instant

---

## What to Test

Before going live, verify:

- [ ] Dashboard loads without errors
- [ ] Retrieval works (check Retrieved Chunks section)
- [ ] LLM generation works (click "Generate Answer")
- [ ] Citations appear and are verified
- [ ] Confidence scores are computed
- [ ] Fallback works (try: "How do I deploy to AWS Lambda?")
- [ ] No API keys visible in UI
- [ ] Mobile view looks reasonable

If all pass → you're ready to deploy! 🚀
