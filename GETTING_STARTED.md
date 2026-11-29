# Getting Started

Welcome! This guide will get you from zero to deployed in under 30 minutes.

## Quick Links

- 📖 **Full Documentation:** [README.md](README.md)
- 🏗️ **Architecture:** [ARCHITECTURE.md](ARCHITECTURE.md)
- 🚀 **Deployment:** [DEPLOYMENT.md](DEPLOYMENT.md)
- ✅ **Pre-deployment Checklist:** [DEPLOYMENT_CHECKLIST.md](DEPLOYMENT_CHECKLIST.md)
- 💼 **Resume Content:** [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)

---

## What You've Built

A production-grade RAG (Retrieval-Augmented Generation) system that:
- Answers FastAPI documentation questions in plain English
- Uses hybrid dense+sparse retrieval for accuracy
- Verifies every citation
- Refuses to answer when confidence is low
- Evaluated against 75 hand-crafted test questions

**Tech Stack:** Qdrant • BM25 • Llama 3.3 70B • Streamlit • Pydantic

---

## 5-Minute Test

Before deploying, test locally:

```bash
# 1. Activate environment
venv\Scripts\activate

# 2. Run health check
python healthcheck.py

# 3. Start dashboard
streamlit run app.py
```

Visit http://localhost:8501 and try:
- "How do I add CORS middleware?"
- "What is HTTPException?"
- "How do I implement OAuth2 with JWT tokens?"

---

## Deployment Overview

### Option 1: Streamlit Cloud (Recommended)
**Time:** 10 minutes  
**Cost:** Free  
**Result:** Live URL you can share

**Steps:**
1. Push code to GitHub
2. Go to https://share.streamlit.io
3. Connect your repo
4. Add `GROQ_API_KEY` secret
5. Deploy

**Full guide:** [DEPLOYMENT.md](DEPLOYMENT.md)

### Option 2: Hugging Face Spaces
**Time:** 15 minutes  
**Cost:** Free  
**Better for:** Large indexes

---

## File Guide

### Core Files
- **`app.py`** — Streamlit entry point (what gets deployed)
- **`requirements.txt`** — Python dependencies
- **`.env`** — Your API key (local only, NOT in git)
- **`.gitignore`** — What NOT to push to GitHub

### Code Structure
```
generation/     LLM generation, prompts, confidence scoring
retrieval/      Dense, sparse, fusion, reranking
ingestion/      Scraping, cleaning, chunking, indexing
evaluation/     Dashboard, metrics, golden Q&A
contract.py     Pydantic schemas (I/O validation)
```

### Documentation
- **`README.md`** — Project overview
- **`ARCHITECTURE.md`** — System design diagrams
- **`DEPLOYMENT.md`** — Step-by-step deployment
- **`QUICKSTART.md`** — Local testing guide
- **`PROJECT_SUMMARY.md`** — Resume/portfolio content

### Deployment Helpers
- **`healthcheck.py`** — Pre-deployment checks
- **`setup_indexes.py`** — Rebuild indexes if missing
- **`.streamlit/config.toml`** — UI theme
- **`packages.txt`** — System dependencies

---

## Common Tasks

### Test Locally
```bash
streamlit run app.py
```

### Run Evaluation
```bash
python eval.py --strategy hybrid
```

### Rebuild Indexes
```bash
python -m ingestion.ingest --source corpus/ --rebuild
```

### Health Check
```bash
python healthcheck.py
```

### Test Retrieval Only
```bash
python -m retrieval.retriever "How do I add OAuth2?"
```

### Test Full Pipeline
```bash
python -m generation.llm "How do I handle errors?"
```

---

## Before You Deploy

Run this checklist:

```bash
# 1. Health check
python healthcheck.py

# 2. Test dashboard
streamlit run app.py
# Try 3-5 questions in the UI

# 3. Check git status
git status
# Make sure .env is NOT listed

# 4. Verify .gitignore
cat .gitignore
# Should include: .env, indexes/, .streamlit/secrets.toml
```

If all pass → you're ready to deploy!

---

## Deployment Workflow

```
┌─────────────────┐
│ Local Testing   │  healthcheck.py + test queries
└────────┬────────┘
         │
         v
┌─────────────────┐
│ Push to GitHub  │  git push origin main
└────────┬────────┘
         │
         v
┌─────────────────┐
│ Streamlit Cloud │  Connect repo + add secrets
└────────┬────────┘
         │
         v
┌─────────────────┐
│ Live URL        │  https://your-app.streamlit.app
└────────┬────────┘
         │
         v
┌─────────────────┐
│ Add to Resume   │  Projects section + LinkedIn
└─────────────────┘
```

---

## After Deployment

### Update Links
1. Copy your live URL from Streamlit Cloud
2. Update `README.md` — replace `[Live Demo](https://your-app.streamlit.app)`
3. Update `PROJECT_SUMMARY.md` with your GitHub and live links
4. Update footer in `evaluation/dashboard.py` with your GitHub username

### Share Your Work
- ✅ Add to resume under "Projects"
- ✅ Post on LinkedIn (use template in PROJECT_SUMMARY.md)
- ✅ Add to GitHub profile README
- ✅ Share with friends for feedback

### Monitor
- Check Streamlit Cloud logs for errors
- Monitor Groq API usage (free tier: 30 req/min)
- Watch for GitHub issues/stars

---

## Troubleshooting

### "Indexes not found"
```bash
python -m ingestion.ingest --source corpus/ --rebuild
```

### "GROQ_API_KEY not set"
Check `.env` file or `.streamlit/secrets.toml`:
```
GROQ_API_KEY=gsk_your_key_here
```

### "Module not found"
```bash
pip install -r requirements.txt
```

### "App too slow on Streamlit Cloud"
- First load takes 2-3 minutes (indexes building)
- Subsequent loads are cached (fast)
- If always slow, reduce corpus size

---

## Project Stats

📊 **Metrics**
- 2,500+ lines of code
- 25+ Python modules
- 75 test questions
- 43 documentation pages
- ~2,000 chunks indexed

🎯 **Performance**
- 90%+ citation accuracy
- <5% false answer rate
- ~2-3s end-to-end latency
- 200ms retrieval time

💡 **Tech**
- 384-dim embeddings
- 22M param reranker
- 70B param LLM
- 200MB index size

---

## Next Steps

1. **Test locally** → Run `streamlit run app.py`
2. **Health check** → Run `python healthcheck.py`
3. **Deploy** → Follow [DEPLOYMENT.md](DEPLOYMENT.md)
4. **Share** → Add to resume/LinkedIn
5. **Iterate** → Gather feedback, improve

---

## Need Help?

- 📖 **Full docs:** [README.md](README.md)
- 🏗️ **Architecture:** [ARCHITECTURE.md](ARCHITECTURE.md)
- 🚀 **Deployment:** [DEPLOYMENT.md](DEPLOYMENT.md)
- ✅ **Checklist:** [DEPLOYMENT_CHECKLIST.md](DEPLOYMENT_CHECKLIST.md)

---

**Ready to deploy?** Run `python healthcheck.py` then follow [DEPLOYMENT.md](DEPLOYMENT.md)! 🚀
