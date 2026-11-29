# Deployment Checklist

Use this checklist before pushing to GitHub and deploying to Streamlit Cloud.

## Pre-Push Checklist

### Local Testing
- [ ] Run `python healthcheck.py` - all checks pass
- [ ] Test dashboard locally: `streamlit run app.py`
- [ ] Try 3-5 test questions in the UI
- [ ] Verify LLM generation works (not just retrieval)
- [ ] Check that citations appear correctly
- [ ] Test fallback case (try: "How do I deploy to AWS Lambda?")

### Code Quality
- [ ] No hardcoded API keys in code
- [ ] All `print()` debug statements removed or converted to logging
- [ ] No TODO comments in production code
- [ ] All imports work (no missing dependencies)
- [ ] No absolute file paths (use `Path(__file__).parent`)

### Files & Configuration
- [ ] `.env` file exists locally (but NOT in git)
- [ ] `.gitignore` includes `.env` and `indexes/`
- [ ] `requirements.txt` has all dependencies
- [ ] `app.py` exists in root
- [ ] `.streamlit/config.toml` exists
- [ ] `.streamlit/secrets.toml` NOT in git (should be in `.gitignore`)
- [ ] `README.md` has clear instructions
- [ ] `DEPLOYMENT.md` has step-by-step guide

### Documentation
- [ ] Update `README.md` with your GitHub username in footer
- [ ] Update GitHub link in `evaluation/dashboard.py` footer
- [ ] Add project description to README
- [ ] Include tech stack and architecture diagram
- [ ] Add setup instructions for local development

## Git Preparation

### Initialize Repository (if not done)
```bash
git init
git add .
git status  # Check what's being committed
```

### Verify Nothing Sensitive
```bash
# Make sure these are NOT in git:
git status | grep -E '\.env|secrets\.toml'
# Should return nothing

# Check .gitignore
cat .gitignore
```

### Create Initial Commit
```bash
git add .
git commit -m "Initial commit: FastAPI RAG Copilot

- Hybrid retrieval with Qdrant + BM25
- Cross-encoder reranking
- Llama 3.3 70B generation via Groq
- Citation verification and confidence scoring
- Streamlit dashboard for interactive queries
- 75-question evaluation suite"
```

### Push to GitHub
```bash
# Create repo on github.com first, then:
git remote add origin https://github.com/yourusername/fastapi-rag-copilot.git
git branch -M main
git push -u origin main
```

## Streamlit Cloud Deployment

### Setup
- [ ] Go to https://share.streamlit.io
- [ ] Sign in with GitHub
- [ ] Click "New app"
- [ ] Select repository: `yourusername/fastapi-rag-copilot`
- [ ] Main file path: `app.py`
- [ ] Python version: `3.11` (or your version)

### Configure Secrets
- [ ] Click "Advanced settings"
- [ ] Add to Secrets section:
```toml
GROQ_API_KEY = "gsk_your_actual_key_here"
```
- [ ] Save secrets

### Deploy
- [ ] Click "Deploy"
- [ ] Wait 3-5 minutes for build
- [ ] Check logs for errors

### Post-Deployment Testing
- [ ] Visit your app URL: `https://yourusername-fastapi-rag-copilot.streamlit.app`
- [ ] Test that it loads without errors
- [ ] Try retrieval (should see chunks)
- [ ] Try generation (click "Generate Answer")
- [ ] Verify citations work
- [ ] Check mobile view
- [ ] Share with 1-2 people for feedback

## Post-Deployment

### Update Links
- [ ] Copy your live URL
- [ ] Update `README.md` with live demo link
- [ ] Update `PROJECT_SUMMARY.md` with live link
- [ ] Add link to LinkedIn profile
- [ ] Add link to resume

### Documentation
- [ ] Add screenshot to README
- [ ] Record 30-60 second demo video (optional but recommended)
- [ ] Write LinkedIn post announcing project
- [ ] Share on Twitter/X with #RAG #AI #Python tags

### Maintenance
- [ ] Set up GitHub notifications for issues
- [ ] Monitor Streamlit Cloud logs for errors
- [ ] Check Groq API usage (free tier limits)
- [ ] Consider adding analytics (Streamlit analytics)

## Troubleshooting Guide

### "App is taking too long to load"
- Indexes might be rebuilding
- Check Streamlit logs for progress
- First load takes 2-3 minutes, then cached

### "Module not found" errors
- Check `requirements.txt` has all deps
- Verify Python version matches local
- Check logs for specific missing module

### "GROQ_API_KEY not set"
- Verify secrets are configured in Streamlit Cloud
- Check exact key name matches
- Try redeploying with new secrets

### "Out of memory"
- Reduce corpus size (fewer pages)
- Use smaller embedding model
- Contact Streamlit support for resource limits

### App works locally but fails in cloud
- Check environment variables
- Verify all file paths are relative
- Check for OS-specific code (Path vs \\)
- Review Streamlit Cloud logs

## Success Criteria

✅ App loads in <10 seconds (after first build)  
✅ Retrieval returns results for valid questions  
✅ LLM generation works without errors  
✅ Citations are verified and displayed  
✅ Fallback works for out-of-scope questions  
✅ No API keys visible in UI or source  
✅ Mobile view is usable  
✅ No broken links in documentation  

## Final Steps

- [ ] Add project to resume under "Projects" section
- [ ] Update portfolio website with live link
- [ ] Add to LinkedIn "Featured" section
- [ ] Include in GitHub profile README
- [ ] Star your own repo (yes, really - shows activity)
- [ ] Write a detailed README with architecture diagram

---

**🎉 Congratulations!** Your FastAPI RAG Copilot is live and ready to show off in interviews!

**Live URL:** `https://your-app.streamlit.app` (update this after deployment)
