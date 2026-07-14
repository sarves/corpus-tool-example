"""
Web Corpus Analyzer — Streamlit App
------------------------------------
Give it a base URL. It crawls up to N pages (default 20) starting from that
URL, staying on the same domain, extracts the paragraph text from each page,
and runs the same corpus-analysis pipeline as the original notebook:

  1. Corpus collection (crawl + scrape)
  2. Cleaning with regular expressions
  3. Tokenisation & frequency analysis (NLTK)
  4. Visualisation (matplotlib bar charts, histogram)
  5. Word co-occurrence heatmap
  6. Simple NLP pipeline (spaCy: tokens, lemmas, POS, NER)
"""

import re
import time
from collections import deque
from urllib.parse import urljoin, urlparse

import numpy as np
import requests
import streamlit as st
from bs4 import BeautifulSoup

import matplotlib.pyplot as plt

import nltk
from nltk import FreqDist

import spacy

# --------------------------------------------------------------------------
# Page config
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Web Corpus Analyzer",
    page_icon="📰",
    layout="wide",
)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; CorpusAnalyzerBot/1.0; "
        "+https://streamlit.io) Python-requests"
    )
}

# --------------------------------------------------------------------------
# One-time setup (cached so it only runs once per session/deployment)
# --------------------------------------------------------------------------


@st.cache_resource(show_spinner="Downloading NLTK data...")
def setup_nltk():
    for pkg in ["punkt", "punkt_tab", "stopwords"]:
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass
    from nltk.corpus import stopwords

    return set(stopwords.words("english"))


@st.cache_resource(show_spinner="Loading spaCy model...")
def setup_spacy():
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        # Model not installed — fall back to a blank pipeline (tokenisation only)
        return spacy.blank("en")


# --------------------------------------------------------------------------
# Task 1: Crawling + corpus collection
# --------------------------------------------------------------------------


def get_text_from_html(html):
    """Extract paragraph text from a page's HTML (same idea as the notebook)."""
    soup = BeautifulSoup(html, "html.parser")
    paragraphs = soup.find_all("p")
    page_text = ""
    for p in paragraphs:
        page_text += p.get_text() + "\n"
    return page_text


def crawl_site(base_url, max_pages=20, timeout=10, same_domain_only=True, progress_cb=None):
    """
    Breadth-first crawl starting at base_url, staying on the same domain,
    collecting up to max_pages pages. Returns a list of dicts:
    {"url": ..., "html": ..., "text": ..., "status": "ok"/"error", "error": msg}
    """
    parsed_base = urlparse(base_url)
    domain = parsed_base.netloc

    visited = set()
    queue = deque([base_url])
    pages = []

    while queue and len(pages) < max_pages:
        url = queue.popleft()
        url = urlparse(url)._replace(fragment="").geturl()

        if url in visited:
            continue
        visited.add(url)

        record = {"url": url, "html": "", "text": "", "status": "ok", "error": ""}

        try:
            resp = requests.get(url, headers=HEADERS, timeout=timeout)
            resp.raise_for_status()
            content_type = resp.headers.get("Content-Type", "")
            if "text/html" not in content_type:
                record["status"] = "skipped"
                record["error"] = f"non-HTML content-type: {content_type}"
                pages.append(record)
                if progress_cb:
                    progress_cb(len(pages), max_pages, url, record["status"])
                continue

            html = resp.text
            record["html"] = html
            record["text"] = get_text_from_html(html)
            pages.append(record)

            # discover more same-domain links to keep the queue full
            if len(pages) + len(queue) < max_pages * 3:
                soup = BeautifulSoup(html, "html.parser")
                for a in soup.find_all("a", href=True):
                    link = urljoin(url, a["href"])
                    parsed_link = urlparse(link)
                    if parsed_link.scheme not in ("http", "https"):
                        continue
                    link = parsed_link._replace(fragment="").geturl()
                    if same_domain_only and parsed_link.netloc != domain:
                        continue
                    if link not in visited:
                        queue.append(link)

        except Exception as e:
            record["status"] = "error"
            record["error"] = str(e)
            pages.append(record)

        if progress_cb:
            progress_cb(len(pages), max_pages, url, record["status"])

    return pages


# --------------------------------------------------------------------------
# Task 2: Cleaning
# --------------------------------------------------------------------------


def clean_corpus(raw_text):
    text = re.sub(r"<.*?>", " ", raw_text)
    text = re.sub(r"\n+", "\n", text)
    text = re.sub(r"\s+", " ", text)
    sentence_text = re.sub(r"([.!?])", r"\1\n", text)
    return text, sentence_text


# --------------------------------------------------------------------------
# Task 3: Tokenisation & frequency
# --------------------------------------------------------------------------


def tokenise(clean_text, stop_words):
    text_lower = clean_text.lower()
    tokens = nltk.word_tokenize(text_lower)
    clean_tokens = [w for w in tokens if w.isalpha()]
    content_words = [w for w in clean_tokens if w not in stop_words]
    return clean_tokens, content_words


# --------------------------------------------------------------------------
# Task 5: Co-occurrence
# --------------------------------------------------------------------------


def compute_cooccurrence(content_words, selected_words, window_size=2):
    cooccurrence_counts = {}
    for i in range(len(content_words)):
        target_word = content_words[i]
        start = max(0, i - window_size)
        end = min(len(content_words), i + window_size + 1)
        for j in range(start, end):
            if i != j:
                context_word = content_words[j]
                pair = (target_word, context_word)
                cooccurrence_counts[pair] = cooccurrence_counts.get(pair, 0) + 1

    matrix = []
    for w1 in selected_words:
        row = [cooccurrence_counts.get((w1, w2), 0) for w2 in selected_words]
        matrix.append(row)
    return np.array(matrix)


# --------------------------------------------------------------------------
# Sidebar — inputs
# --------------------------------------------------------------------------

st.title("📰 Web Corpus Analyzer")
st.caption(
    "Give it a starting URL. It crawls that site, builds a small text corpus, "
    "and runs a full NLP analysis: word frequencies, cleaning, tokenisation, "
    "a co-occurrence heatmap, and a spaCy POS/NER pass."
)

with st.sidebar:
    st.header("Settings")
    base_url = st.text_input(
        "Base URL",
        placeholder="https://example.com/news",
        help="The crawler starts here and follows links on the same domain.",
    )
    max_pages = st.slider("Number of pages to crawl", min_value=1, max_value=40, value=20)
    same_domain_only = st.checkbox("Stay on the same domain", value=True)
    window_size = st.slider("Co-occurrence window size", min_value=1, max_value=5, value=2)
    top_n_cooc_words = st.slider("Words in co-occurrence heatmap", min_value=4, max_value=15, value=8)
    run_button = st.button("Run analysis", type="primary", use_container_width=True)

    st.divider()
    st.caption(
        "This app only follows links found on the pages it visits — it does not "
        "use a search engine. Some sites block automated requests, in which case "
        "those pages will show up as errors below."
    )

# --------------------------------------------------------------------------
# Main run
# --------------------------------------------------------------------------

if run_button:
    if not base_url or not base_url.strip():
        st.error("Please enter a base URL first.")
        st.stop()

    parsed = urlparse(base_url)
    if parsed.scheme not in ("http", "https"):
        st.error("Please enter a full URL, including http:// or https://")
        st.stop()

    stop_words = setup_nltk()
    nlp = setup_spacy()

    # --- Task 1: crawl ---
    st.header("1. Corpus collection")
    progress_bar = st.progress(0, text="Starting crawl...")
    log_box = st.empty()
    log_lines = []

    def progress_cb(done, total, url, status):
        progress_bar.progress(min(done / total, 1.0), text=f"Crawled {done}/{total} pages")
        icon = {"ok": "✅", "error": "❌", "skipped": "⏭️"}.get(status, "•")
        log_lines.append(f"{icon} {url}")
        log_box.code("\n".join(log_lines[-12:]), language=None)

    start_time = time.time()
    pages = crawl_site(
        base_url,
        max_pages=max_pages,
        same_domain_only=same_domain_only,
        progress_cb=progress_cb,
    )
    elapsed = time.time() - start_time
    progress_bar.empty()

    ok_pages = [p for p in pages if p["status"] == "ok" and p["text"].strip()]
    error_pages = [p for p in pages if p["status"] != "ok"]

    col1, col2, col3 = st.columns(3)
    col1.metric("Pages fetched", len(pages))
    col2.metric("Pages with usable text", len(ok_pages))
    col3.metric("Time taken", f"{elapsed:.1f}s")

    with st.expander(f"Page-by-page log ({len(pages)} pages)"):
        for p in pages:
            if p["status"] == "ok":
                st.write(f"✅ {p['url']}  —  {len(p['text'])} characters of text")
            elif p["status"] == "skipped":
                st.write(f"⏭️ {p['url']}  —  skipped ({p['error']})")
            else:
                st.write(f"❌ {p['url']}  —  error: {p['error']}")

    if not ok_pages:
        st.error(
            "Couldn't extract any usable text from the crawled pages. Try a "
            "different base URL, or increase the page count."
        )
        st.stop()

    corpus_text = "\n".join(p["text"] for p in ok_pages)

    with st.expander("Preview raw corpus (first 1000 characters)"):
        st.text(corpus_text[:1000])

    # --- Task 2: cleaning ---
    st.header("2. Cleaning the corpus")
    clean_text, sentence_text = clean_corpus(corpus_text)
    with st.expander("Preview cleaned corpus (first 1000 characters)"):
        st.text(clean_text[:1000])

    # --- Task 3: tokenisation & frequency ---
    st.header("3. Tokenisation and frequency analysis")
    clean_tokens, content_words = tokenise(clean_text, stop_words)

    total_tokens = len(clean_tokens)
    total_unique_words = len(set(clean_tokens))

    col1, col2 = st.columns(2)
    col1.metric("Total tokens", total_tokens)
    col2.metric("Unique words", total_unique_words)

    if total_tokens == 0:
        st.warning("No alphabetic tokens were found in this corpus — analysis stops here.")
        st.stop()

    fdist = FreqDist(clean_tokens)
    content_fdist = FreqDist(content_words)

    tab1, tab2 = st.tabs(["Before stop-word removal", "After stop-word removal"])
    with tab1:
        st.dataframe(fdist.most_common(20), column_config={"0": "Word", "1": "Count"}, use_container_width=True)
    with tab2:
        st.dataframe(
            content_fdist.most_common(20), column_config={"0": "Word", "1": "Count"}, use_container_width=True
        )

    # --- Task 4: visualisation ---
    st.header("4. Visualisation")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("20 most frequent words")
        most_common = fdist.most_common(20)
        words = [w for w, c in most_common]
        counts = [c for w, c in most_common]
        fig, ax = plt.subplots()
        ax.bar(words, counts)
        ax.set_xlabel("Words")
        ax.set_ylabel("Frequency")
        ax.set_title("20 most frequent words")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.subheader("20 most frequent words (stop words removed)")
        most_common_content = content_fdist.most_common(20)
        words2 = [w for w, c in most_common_content]
        counts2 = [c for w, c in most_common_content]
        fig, ax = plt.subplots()
        ax.bar(words2, counts2, color="darkorange")
        ax.set_xlabel("Words")
        ax.set_ylabel("Frequency")
        ax.set_title("20 most frequent words (no stop words)")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Distribution of word lengths")
    word_lengths = [len(w) for w in clean_tokens]
    fig, ax = plt.subplots()
    ax.hist(word_lengths, bins=range(1, max(word_lengths) + 2), color="seagreen")
    ax.set_xlabel("Word length")
    ax.set_ylabel("Number of words")
    ax.set_title("Distribution of word lengths")
    st.pyplot(fig)
    plt.close(fig)

    # --- Task 5: co-occurrence heatmap ---
    st.header("5. Word co-occurrence heatmap")
    st.caption("Rows = target words, columns = context words, values = how often they co-occur nearby.")

    selected_words = [w for w, c in content_fdist.most_common(top_n_cooc_words)]
    if len(selected_words) >= 2:
        matrix = compute_cooccurrence(content_words, selected_words, window_size=window_size)

        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(matrix)
        ax.set_xticks(range(len(selected_words)))
        ax.set_xticklabels(selected_words, rotation=45, ha="right")
        ax.set_yticks(range(len(selected_words)))
        ax.set_yticklabels(selected_words)
        fig.colorbar(im, label="Co-occurrence count")
        ax.set_title("Word co-occurrence heatmap")
        for i in range(len(selected_words)):
            for j in range(len(selected_words)):
                ax.text(j, i, matrix[i, j], ha="center", va="center", color="white")
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("Not enough distinct content words to build a co-occurrence heatmap.")

    # --- Task 6: spaCy pipeline ---
    st.header("6. Simple NLP pipeline (spaCy)")
    if nlp.meta.get("name") == "core_web_sm" or "tagger" in nlp.pipe_names:
        st.caption("Using spaCy's `en_core_web_sm` model (POS tags + named entities).")
    else:
        st.warning(
            "The full `en_core_web_sm` spaCy model isn't installed, so only "
            "tokenisation is available (no POS tags or named entities)."
        )

    sample_text = clean_text[:2000]
    doc = nlp(sample_text)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Tokens, lemmas, POS tags (sample)")
        if "tagger" in nlp.pipe_names or "lemmatizer" in nlp.pipe_names:
            rows = [(t.text, t.lemma_, t.pos_) for t in doc if t.is_alpha][:40]
            st.dataframe(rows, column_config={"0": "Token", "1": "Lemma", "2": "POS"}, use_container_width=True)
        else:
            rows = [t.text for t in doc if t.is_alpha][:40]
            st.write(rows)

    with col2:
        st.subheader("Named entities (sample)")
        if doc.ents:
            ent_rows = [(e.text, e.label_) for e in doc.ents]
            st.dataframe(ent_rows, column_config={"0": "Entity", "1": "Label"}, use_container_width=True)
        else:
            st.write("No named entities found in this sample (or model unavailable).")

    if "tagger" in nlp.pipe_names:
        st.subheader("POS tag frequency")
        pos_tags = [t.pos_ for t in doc if t.is_alpha and t.pos_]
        if pos_tags:
            pos_fdist = FreqDist(pos_tags)
            most_common_pos = pos_fdist.most_common()
            tags = [t for t, c in most_common_pos]
            tag_counts = [c for t, c in most_common_pos]
            fig, ax = plt.subplots()
            ax.bar(tags, tag_counts, color="slateblue")
            ax.set_xlabel("POS tag")
            ax.set_ylabel("Frequency")
            ax.set_title("POS tag frequency")
            st.pyplot(fig)
            plt.close(fig)

    # --- Downloads ---
    st.header("Downloads")
    col1, col2, col3 = st.columns(3)
    col1.download_button("Download raw corpus (.txt)", corpus_text, file_name="corpus.txt")
    col2.download_button("Download cleaned corpus (.txt)", sentence_text, file_name="clean_corpus.txt")
    col3.download_button(
        "Download URL list (.txt)",
        "\n".join(p["url"] for p in ok_pages),
        file_name="urls.txt",
    )

else:
    st.info("Enter a base URL in the sidebar and click **Run analysis** to get started.")
