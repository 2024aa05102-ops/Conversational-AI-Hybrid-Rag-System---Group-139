"""
Hybrid RAG QA - Standalone Streamlit Application
=================================================
Dense (FAISS + Sentence-Transformers) + Sparse (BM25) + RRF Fusion
with google/flan-t5-base generation.

Run:  streamlit run streamlit_app.py
"""

import json
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import faiss
import nltk
from nltk.tokenize import word_tokenize
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
DATA_DIR = os.path.join(os.path.abspath("."), "rag_data")
CORPUS_PATH = os.path.join(DATA_DIR, "corpus.jsonl")
FAISS_PATH = os.path.join(DATA_DIR, "faiss.index")
EMB_PATH = os.path.join(DATA_DIR, "embeddings.npy")
RESULTS_PATH = os.path.join(DATA_DIR, "evaluation_results.csv")
QUESTIONS_PATH = os.path.join(DATA_DIR, "questions_100.json")

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
GEN_MODEL_NAME = "google/flan-t5-base"

DENSE_TOP_K_DEFAULT = 10
SPARSE_TOP_K_DEFAULT = 10
RRF_K_DEFAULT = 60
RRF_TOP_N_DEFAULT = 6


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass
class Chunk:
    chunk_id: str
    url: str
    title: str
    text: str


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------
def tokenize(text: str) -> List[str]:
    return word_tokenize(text)


def safe_text_for_prompt(text: str, max_chars: int = 1500) -> str:
    return text[:max_chars]


# ---------------------------------------------------------------------------
# Loading / caching
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading corpus...")
def load_corpus() -> List[Chunk]:
    if not os.path.exists(CORPUS_PATH):
        return []
    chunks: List[Chunk] = []
    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line.strip())
            chunks.append(Chunk(**obj))
    return chunks


@st.cache_resource(show_spinner="Loading models & indexes (first run may take a minute)...")
def load_models_and_indexes(_chunks: List[Chunk]):
    """Load embedder, generator, BM25 index, and FAISS index."""
    nltk.download("punkt_tab", quiet=True)
    nltk.download("punkt", quiet=True)

    embedder = SentenceTransformer(EMBED_MODEL_NAME)

    tokenizer = AutoTokenizer.from_pretrained(GEN_MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(GEN_MODEL_NAME)

    def generator_fn(prompt: str) -> str:
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
        outputs = model.generate(**inputs, max_new_tokens=180)
        return tokenizer.decode(outputs[0], skip_special_tokens=True)

    tokenized_corpus = [tokenize(c.text.lower()) for c in _chunks]
    bm25 = BM25Okapi(tokenized_corpus)

    if os.path.exists(FAISS_PATH):
        faiss_index = faiss.read_index(FAISS_PATH)
    else:
        texts = [c.text for c in _chunks]
        embeddings = embedder.encode(
            texts, show_progress_bar=True, normalize_embeddings=True
        )
        embedding_dim = embeddings.shape[1]
        faiss_index = faiss.IndexFlatIP(embedding_dim)
        faiss_index.add(embeddings.astype("float32"))
        np.save(EMB_PATH, embeddings)
        faiss.write_index(faiss_index, FAISS_PATH)

    return embedder, generator_fn, bm25, faiss_index


@st.cache_data(show_spinner=False)
def load_eval_results() -> pd.DataFrame:
    if os.path.exists(RESULTS_PATH):
        return pd.read_csv(RESULTS_PATH)
    return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_questions() -> List[dict]:
    if os.path.exists(QUESTIONS_PATH):
        with open(QUESTIONS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


# ---------------------------------------------------------------------------
# Retrieval functions
# ---------------------------------------------------------------------------
def dense_retrieve(
    query: str, embedder, faiss_index, top_k: int
) -> List[Tuple[int, float]]:
    q_emb = embedder.encode([query], normalize_embeddings=True).astype("float32")
    scores, idxs = faiss_index.search(q_emb, top_k)
    return list(zip(idxs[0].tolist(), scores[0].tolist()))


def sparse_retrieve(
    query: str, bm25: BM25Okapi, top_k: int
) -> List[Tuple[int, float]]:
    tokens = tokenize(query.lower())
    scores = bm25.get_scores(tokens)
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [(int(i), float(scores[i])) for i in top_indices]


def rrf_fusion(
    dense_hits: List[Tuple[int, float]],
    sparse_hits: List[Tuple[int, float]],
    k: int,
    top_n: int,
) -> List[Tuple[int, float]]:
    rrf_scores: Dict[int, float] = {}
    for rank, (idx, _) in enumerate(dense_hits, start=1):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k + rank)
    for rank, (idx, _) in enumerate(sparse_hits, start=1):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k + rank)
    ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return ranked[:top_n]


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
def build_prompt(query: str, context_chunks: List[Chunk]) -> str:
    context = "\n\n".join([safe_text_for_prompt(c.text) for c in context_chunks])
    return (
        "You are a helpful assistant. Answer the question using ONLY the context.\n"
        f"Question: {query}\n"
        f"Context:\n{context}\n"
        "Answer:"
    )


def generate_answer(query: str, context_chunks: List[Chunk], generator_fn) -> str:
    prompt = build_prompt(query, context_chunks)
    return generator_fn(prompt).strip()


# ===================================================================
# PAGE CONFIG
# ===================================================================
st.set_page_config(
    page_title="Hybrid RAG QA System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* overall font */
    html, body, [class*="css"] { font-family: 'Inter', 'Segoe UI', sans-serif; }

    /* answer card */
    .answer-card {
        background: linear-gradient(135deg, #f0f4ff 0%, #e8f0fe 100%);
        border-left: 5px solid #4285f4;
        padding: 1.2rem 1.5rem;
        border-radius: 8px;
        margin-bottom: 1rem;
        font-size: 1.05rem;
        line-height: 1.6;
    }

    /* metric card */
    .metric-card {
        background: #ffffff;
        border: 1px solid #e0e0e0;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        text-align: center;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    }
    .metric-card h3 { margin: 0; font-size: 0.85rem; color: #5f6368; font-weight: 500; }
    .metric-card p  { margin: 0.3rem 0 0; font-size: 1.6rem; font-weight: 700; color: #202124; }

    /* chunk card */
    .chunk-card {
        background: #fafafa;
        border: 1px solid #e8e8e8;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
    }
    .chunk-card:hover { border-color: #4285f4; box-shadow: 0 2px 8px rgba(66,133,244,0.15); }
    .chunk-title { font-weight: 600; font-size: 1rem; color: #1a73e8; margin-bottom: 0.3rem; }
    .chunk-meta  { font-size: 0.8rem; color: #80868b; margin-bottom: 0.5rem; }
    .chunk-text  { font-size: 0.9rem; color: #3c4043; line-height: 1.55; }

    /* score badge */
    .score-badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 6px;
    }
    .badge-dense  { background: #e8f5e9; color: #2e7d32; }
    .badge-sparse { background: #fff3e0; color: #e65100; }
    .badge-rrf    { background: #e3f2fd; color: #1565c0; }

    /* sidebar header */
    .sidebar-title { font-size: 1.1rem; font-weight: 700; margin-bottom: 0.5rem; }

    /* tab styling */
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        border-radius: 6px 6px 0 0;
        padding: 8px 20px;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ===================================================================
# LOAD DATA
# ===================================================================
chunks = load_corpus()
if not chunks:
    st.error(
        "Corpus not found. Please run the notebook first to generate "
        "`rag_data/corpus.jsonl`."
    )
    st.stop()

embedder, generator_fn, bm25, faiss_index = load_models_and_indexes(chunks)

# Corpus stats (used in multiple tabs)
unique_urls = list({c.url for c in chunks})
unique_titles = list({c.title for c in chunks})

# ===================================================================
# SIDEBAR
# ===================================================================
with st.sidebar:
    st.markdown('<p class="sidebar-title">Retrieval Settings</p>', unsafe_allow_html=True)

    dense_k = st.slider("Dense top-K", 1, 50, DENSE_TOP_K_DEFAULT)
    sparse_k = st.slider("Sparse top-K", 1, 50, SPARSE_TOP_K_DEFAULT)
    rrf_k = st.slider("RRF k (smoothing)", 1, 200, RRF_K_DEFAULT)
    top_n = st.slider("RRF top-N (final chunks)", 1, 20, RRF_TOP_N_DEFAULT)

    st.divider()
    st.markdown('<p class="sidebar-title">Corpus Stats</p>', unsafe_allow_html=True)
    st.metric("Total Chunks", f"{len(chunks):,}")
    st.metric("Unique Articles", f"{len(unique_titles):,}")

    st.divider()
    st.markdown('<p class="sidebar-title">Models</p>', unsafe_allow_html=True)
    st.caption(f"**Embedder:** {EMBED_MODEL_NAME}")
    st.caption(f"**Generator:** {GEN_MODEL_NAME}")

    st.divider()
    st.caption("ConvAI Assignment 2 - Group 139")

# ===================================================================
# TABS
# ===================================================================
tab_qa, tab_corpus, tab_eval, tab_about = st.tabs(
    ["Ask a Question", "Corpus Explorer", "Evaluation Dashboard", "About"]
)

# ------------------------------------------------------------------
# TAB 1 : Question Answering
# ------------------------------------------------------------------
with tab_qa:
    st.markdown("## Ask the RAG System")
    st.markdown(
        "Type a question below. The system retrieves relevant Wikipedia chunks "
        "using **Dense + BM25 + RRF** fusion, then generates an answer with "
        "**Flan-T5**."
    )

    col_input, col_btn = st.columns([5, 1])
    with col_input:
        query = st.text_input(
            "Your question",
            placeholder="e.g. What causes cancer?",
            label_visibility="collapsed",
        )
    with col_btn:
        ask = st.button("Ask", type="primary", use_container_width=True)

    # Sample questions
    with st.expander("Sample questions that work well"):
        sample_qs = [
            "What causes cancer?",
            "What is the capital of Japan?",
            "What is blockchain technology used for?",
            "What are the effects of climate change?",
            "Who was Rabindranath Tagore?",
        ]
        sample_cols = st.columns(len(sample_qs))
        for i, sq in enumerate(sample_qs):
            with sample_cols[i]:
                if st.button(sq, key=f"sample_{i}", use_container_width=True):
                    query = sq
                    ask = True

    if ask and query and query.strip():
        with st.spinner("Retrieving & generating..."):
            t_start = time.time()

            d_hits = dense_retrieve(query, embedder, faiss_index, dense_k)
            s_hits = sparse_retrieve(query, bm25, sparse_k)
            fused = rrf_fusion(d_hits, s_hits, rrf_k, top_n)

            # Guard against out-of-range indices
            safe_fused = [(i, s) for i, s in fused if 0 <= i < len(chunks)]
            top_chunks = [chunks[idx] for idx, _ in safe_fused]

            answer = generate_answer(query, top_chunks, generator_fn)
            elapsed = time.time() - t_start

        # -- Answer --
        st.markdown(f'<div class="answer-card">{answer}</div>', unsafe_allow_html=True)

        # -- Quick metrics row --
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(
                '<div class="metric-card"><h3>Response Time</h3>'
                f'<p>{elapsed:.2f}s</p></div>',
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                '<div class="metric-card"><h3>Chunks Retrieved</h3>'
                f'<p>{len(safe_fused)}</p></div>',
                unsafe_allow_html=True,
            )
        with m3:
            source_urls = list({chunks[i].url for i, _ in safe_fused})
            st.markdown(
                '<div class="metric-card"><h3>Unique Sources</h3>'
                f'<p>{len(source_urls)}</p></div>',
                unsafe_allow_html=True,
            )
        with m4:
            avg_rrf = (
                np.mean([s for _, s in safe_fused]) if safe_fused else 0.0
            )
            st.markdown(
                '<div class="metric-card"><h3>Avg RRF Score</h3>'
                f'<p>{avg_rrf:.4f}</p></div>',
                unsafe_allow_html=True,
            )

        # -- Retrieved chunks --
        st.markdown("### Retrieved Chunks")

        dense_map = {i: s for i, s in d_hits}
        sparse_map = {i: s for i, s in s_hits}

        for rank, (idx, rrf_score) in enumerate(safe_fused, start=1):
            c = chunks[idx]
            d_score = dense_map.get(idx, 0.0)
            s_score = sparse_map.get(idx, 0.0)

            st.markdown(
                f"""<div class="chunk-card">
                <div class="chunk-title">#{rank} &mdash; {c.title}</div>
                <div class="chunk-meta">
                    <span class="score-badge badge-dense">Dense {d_score:.4f}</span>
                    <span class="score-badge badge-sparse">BM25 {s_score:.2f}</span>
                    <span class="score-badge badge-rrf">RRF {rrf_score:.5f}</span>
                    &nbsp;&bull;&nbsp; {c.chunk_id}
                    &nbsp;&bull;&nbsp; <a href="{c.url}" target="_blank">Wikipedia</a>
                </div>
                <div class="chunk-text">{safe_text_for_prompt(c.text, 500)}...</div>
                </div>""",
                unsafe_allow_html=True,
            )

        # -- Score comparison table --
        with st.expander("Full score comparison table"):
            rows = []
            for idx, rrf_score in safe_fused:
                c = chunks[idx]
                rows.append(
                    {
                        "Chunk ID": c.chunk_id,
                        "Title": c.title,
                        "Dense Score": round(dense_map.get(idx, 0.0), 4),
                        "BM25 Score": round(sparse_map.get(idx, 0.0), 4),
                        "RRF Score": round(rrf_score, 5),
                        "URL": c.url,
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# ------------------------------------------------------------------
# TAB 2 : Corpus Explorer
# ------------------------------------------------------------------
with tab_corpus:
    st.markdown("## Corpus Explorer")
    st.markdown(
        "Browse the Wikipedia articles and chunks that make up the knowledge base."
    )

    col_f1, col_f2 = st.columns([2, 3])
    with col_f1:
        selected_title = st.selectbox(
            "Filter by article",
            options=["All articles"] + sorted(set(c.title for c in chunks)),
        )
    with col_f2:
        search_text = st.text_input(
            "Search chunk text", placeholder="Type keywords..."
        )

    # Filter
    filtered = chunks
    if selected_title != "All articles":
        filtered = [c for c in filtered if c.title == selected_title]
    if search_text.strip():
        kw = search_text.strip().lower()
        filtered = [c for c in filtered if kw in c.text.lower()]

    st.caption(f"Showing {len(filtered):,} chunks")

    # Paginate
    page_size = 20
    total_pages = max(1, (len(filtered) + page_size - 1) // page_size)
    page = st.number_input("Page", min_value=1, max_value=total_pages, value=1)
    start_idx = (page - 1) * page_size
    page_chunks = filtered[start_idx : start_idx + page_size]

    for c in page_chunks:
        with st.container():
            st.markdown(
                f"""<div class="chunk-card">
                <div class="chunk-title">{c.title}</div>
                <div class="chunk-meta">
                    {c.chunk_id} &bull;
                    <a href="{c.url}" target="_blank">Source</a>
                </div>
                <div class="chunk-text">{c.text[:600]}{'...' if len(c.text) > 600 else ''}</div>
                </div>""",
                unsafe_allow_html=True,
            )

# ------------------------------------------------------------------
# TAB 3 : Evaluation Dashboard
# ------------------------------------------------------------------
with tab_eval:
    st.markdown("## Evaluation Dashboard")

    results_df = load_eval_results()
    if results_df.empty:
        st.info(
            "No evaluation results found. Run the evaluation pipeline in the "
            "notebook first to generate `rag_data/evaluation_results.csv`."
        )
    else:
        # --- Summary metrics ---
        st.markdown("### Summary Metrics")

        metric_cols = st.columns(6)
        metric_defs = [
            ("MRR (URL)", "mrr_url"),
            ("Precision@5", "precision_at_5"),
            ("ROUGE-L", "rouge_l"),
            ("Exact Match", "exact_match"),
            ("Token F1", "token_f1"),
            ("Avg Response Time", "response_time"),
        ]
        for i, (label, col_name) in enumerate(metric_defs):
            with metric_cols[i]:
                if col_name in results_df.columns:
                    val = results_df[col_name].mean()
                    fmt = f"{val:.2f}s" if col_name == "response_time" else f"{val:.4f}"
                    st.markdown(
                        f'<div class="metric-card"><h3>{label}</h3>'
                        f'<p>{fmt}</p></div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f'<div class="metric-card"><h3>{label}</h3>'
                        f'<p>N/A</p></div>',
                        unsafe_allow_html=True,
                    )

        st.markdown("")  # spacer

        # --- Ablation comparison ---
        st.markdown("### Retrieval Ablation (Dense vs Sparse vs Hybrid)")
        abl_cols = st.columns(3)
        for i, (label, col_name) in enumerate(
            [("Dense-only MRR", "dense_mrr"), ("Sparse-only MRR", "sparse_mrr"), ("Hybrid MRR", "mrr_url")]
        ):
            with abl_cols[i]:
                if col_name in results_df.columns:
                    val = results_df[col_name].mean()
                    st.markdown(
                        f'<div class="metric-card"><h3>{label}</h3>'
                        f'<p>{val:.4f}</p></div>',
                        unsafe_allow_html=True,
                    )

        st.markdown("")

        # --- Charts ---
        st.markdown("### Metric Distributions")
        chart_c1, chart_c2 = st.columns(2)

        with chart_c1:
            if "mrr_url" in results_df.columns:
                st.bar_chart(
                    results_df["mrr_url"].value_counts().sort_index(),
                    use_container_width=True,
                )
                st.caption("MRR (URL level) distribution")

        with chart_c2:
            if "rouge_l" in results_df.columns:
                st.bar_chart(
                    pd.cut(results_df["rouge_l"], bins=10)
                    .value_counts()
                    .sort_index()
                    .rename(lambda x: f"{x.left:.1f}-{x.right:.1f}"),
                    use_container_width=True,
                )
                st.caption("ROUGE-L distribution")

        # --- Per-category breakdown ---
        if "category" in results_df.columns:
            st.markdown("### Performance by Question Category")
            cat_metrics = (
                results_df.groupby("category")
                .agg(
                    count=("question_id", "size"),
                    mrr_url=("mrr_url", "mean"),
                    rouge_l=("rouge_l", "mean"),
                    token_f1=("token_f1", "mean")
                    if "token_f1" in results_df.columns
                    else ("mrr_url", "size"),
                )
                .round(4)
                .sort_values("mrr_url", ascending=False)
            )
            st.dataframe(cat_metrics, use_container_width=True)

        # --- Full results table ---
        with st.expander("Full evaluation results table"):
            display_cols = [
                c
                for c in [
                    "question_id",
                    "category",
                    "question",
                    "mrr_url",
                    "precision_at_5",
                    "rouge_l",
                    "exact_match",
                    "token_f1",
                    "response_time",
                ]
                if c in results_df.columns
            ]
            st.dataframe(
                results_df[display_cols],
                use_container_width=True,
                hide_index=True,
                height=400,
            )

# ------------------------------------------------------------------
# TAB 4 : About
# ------------------------------------------------------------------
with tab_about:
    st.markdown("## About This System")

    st.markdown(
        """
        ### Architecture

        This is a **Hybrid Retrieval-Augmented Generation (RAG)** system that
        combines two complementary retrieval strategies with a neural language
        model for answer generation.

        | Component | Technology |
        |---|---|
        | Dense Retrieval | Sentence-Transformers (`all-MiniLM-L6-v2`) + FAISS |
        | Sparse Retrieval | BM25 (Okapi) |
        | Fusion | Reciprocal Rank Fusion (RRF) |
        | Generation | Google Flan-T5 Base |
        | Corpus | 500 Wikipedia articles (200 fixed + 300 random) |

        ### How It Works

        1. **Corpus Building** - 500 Wikipedia articles are fetched, cleaned,
           and split into overlapping chunks (200-400 tokens, 50-token overlap).
        2. **Indexing** - Each chunk is indexed in both a FAISS dense vector
           index and a BM25 sparse index.
        3. **Retrieval** - Given a query, top-K results from each index are
           retrieved independently.
        4. **Fusion** - Reciprocal Rank Fusion combines ranked lists using:
           `RRF_score(d) = sum(1 / (k + rank_i(d)))` with `k = 60`.
        5. **Generation** - Top-N fused chunks are concatenated into a prompt
           and passed to Flan-T5 for answer generation.

        ### Evaluation Metrics

        | Metric | Description |
        |---|---|
        | **MRR (URL-level)** | Mean Reciprocal Rank at the document level |
        | **Precision@5** | Is the correct source in top-5 results? |
        | **ROUGE-L** | Longest common subsequence overlap with gold answer |
        | **Exact Match** | Strict string equality after normalization |
        | **Token F1** | Token-level precision/recall balance |
        | **Response Time** | End-to-end latency per query |
        | **Entity Coverage** | Novel metric for content grounding |
        | **Hallucination Proxy** | Novel metric for detecting unsupported claims |

        ### Group 139

        | Name | Student ID |
        |---|---|
        | Himanshu Singh | 2024AA05104 |
        | Gaurav Singh | 2024AA05328 |
        | Siddhartha Deepak | 2024AA05237 |
        | Prachi Pal | 2024AA05102 |
        | Avanish Kumar Singh | 2024AA05353 |
        """
    )
