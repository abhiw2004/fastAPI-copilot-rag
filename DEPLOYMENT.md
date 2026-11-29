# Deployment Guide

## Streamlit Community Cloud Deployment

### Prerequisites
1. GitHub account
2. Groq API key (free at https://console.groq.com/keys)

### Steps

#### 1. Push to GitHub
```bash
git init
git add .
git commit -m "Initial commit: FastAPI RAG Copilot"
git remote add origin https://github.com/yourusername/fastapi-rag-copilot.git
git push -u origin main
```

#### 2. Deploy to Streamlit Cloud
1. Go to https://share.streamlit.io
2. Sign in with GitHub
3. Click **"New app"**
4. Select your repository: `yourusername/fastapi-rag-copilot`
5. Set **Main file path**: `app.py`
6. Set **Python version**: `3.11` (or your version)
7. Click **"Advanced settings"**

#### 3. Add Secrets
In the "Secrets" section, paste:
```toml
GROQ_API_KEY = "gsk_your_actual_key_here"
```

#### 4. Deploy
Click **"Deploy"** and wait 3-5 minutes for the first build.

---

## Important Notes

### Index Files
The `indexes/` folder is **gitignored** because it's large (200MB+). Two options:

**Option A: Auto-rebuild on startup** (current setup)
- The app checks if indexes exist
- If missing, runs `setup_indexes.py` to rebuild them
- First load takes 2-3 minutes, then cached

**Option B: Upload pre-built indexes**
- Compress `indexes/` folder: `tar -czf indexes.tar.gz indexes/`
- Upload to GitHub Releases or external storage (S3, Google Drive)
- Modify `setup_indexes.py` to download and extract on startup

### Corpus Files
If you want the app to work offline:
- Remove `corpus/` from `.gitignore`
- Commit corpus files to repo
- Indexes will rebuild from corpus on first run

If corpus is too large:
- Keep only 20-30 most important pages
- Update `ingestion/scrape_corpus.py` to fetch fewer pages
- Smaller corpus = faster cold starts

---

## Alternative Deployment: Hugging Face Spaces

1. Create Space: https://huggingface.co/spaces
2. Select **Streamlit** as framework
3. Upload all files including `app.py`
4. Add `GROQ_API_KEY` to Space secrets
5. Auto-deployed

**Advantages:** Better for large indexes, persistent storage

---

## Deployment Checklist

- [ ] Remove `.env` from repo (already in `.gitignore`)
- [ ] Test locally: `streamlit run app.py`
- [ ] Commit all changes
- [ ] Push to GitHub
- [ ] Deploy on Streamlit Cloud
- [ ] Add `GROQ_API_KEY` to secrets
- [ ] Test live deployment
- [ ] Add live URL to resume

---

## Troubleshooting

**"Module not found" errors:**
- Check `requirements.txt` has all dependencies
- Streamlit Cloud auto-installs from `requirements.txt`

**"Indexes not found" on every refresh:**
- Check `setup_indexes.py` is in root directory
- Verify corpus files are present (or remove auto-rebuild)

**Groq API rate limit:**
- Free tier: 30 requests/minute
- Add rate limiting or upgrade Groq plan
- Consider caching responses with `@st.cache_data`

**App too slow:**
- Reduce corpus size (fewer pages)
- Use smaller embedding model
- Cache model loading with `@st.cache_resource`

---

## Post-Deployment

Your live URL will be:
```
https://yourusername-fastapi-rag-copilot.streamlit.app
```

Add this to your resume under Projects section.
