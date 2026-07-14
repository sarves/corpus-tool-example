# Web Corpus Analyzer

A Streamlit app that turns a single starting URL into a small web corpus and
runs a full NLP analysis on it — the same pipeline as the original take-home
notebook, but automated end to end.

Give it a **base URL**, and it will:

1. Crawl up to **20 pages** (configurable) starting from that URL, following
   links on the same domain.
2. Extract the paragraph text (`<p>` tags) from each page.
3. Clean the text with regular expressions.
4. Tokenise it and compute word frequencies with NLTK.
5. Plot bar charts (most frequent words, before/after stop-word removal) and
   a word-length histogram.
6. Build a word co-occurrence heatmap.
7. Run a spaCy pipeline for POS tags and named entities.

## Project structure

```
corpus-analyzer/
├── app.py              # the Streamlit app
├── requirements.txt    # Python dependencies (incl. the spaCy model wheel)
└── README.md
```

## Run it locally

```bash
git clone <your-repo-url>
cd corpus-analyzer
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app will open at `http://localhost:8501`. The first run downloads NLTK
data and the spaCy English model — this can take a minute; subsequent runs
are cached.

## Deploy on GitHub + Streamlit Community Cloud

1. **Push this project to a new GitHub repo:**

   ```bash
   cd corpus-analyzer
   git init
   git add .
   git commit -m "Initial commit: web corpus analyzer"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo>.git
   git push -u origin main
   ```

2. **Deploy on Streamlit Community Cloud:**
   - Go to [share.streamlit.io](https://share.streamlit.io) and sign in with
     GitHub.
   - Click **"New app"**.
   - Pick your repository, branch (`main`), and set the main file path to
     `app.py`.
   - Click **"Deploy"**.

   Streamlit Cloud will install everything from `requirements.txt`
   automatically, including the spaCy English model (installed directly from
   its wheel URL, so no `spacy download` step is needed at deploy time).

3. Once deployed, you'll get a public URL like
   `https://<your-app-name>.streamlit.app` that you can share.

## Notes & limitations

- The crawler only follows links it finds on the pages it visits (a
  breadth-first crawl) — it doesn't use a search engine, so pick a base URL
  that has several linked articles/pages on it (e.g. a news section or blog
  index) for best results.
- Some sites block automated requests or require JavaScript to render
  content; those pages will show up as errors in the crawl log rather than
  crashing the app.
- Please crawl responsibly — use reasonable page counts and avoid hammering
  sites that don't want to be scraped (check `robots.txt` / terms of use).
