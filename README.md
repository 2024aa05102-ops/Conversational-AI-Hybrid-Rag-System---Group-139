# Hybrid RAG System - ConvAI Assignment 2 (Group 139)

A Hybrid Retrieval-Augmented Generation (RAG) system that combines dense vector retrieval (Sentence Transformers + FAISS), sparse keyword retrieval (BM25), and Reciprocal Rank Fusion (RRF) to answer questions from 500 Wikipedia articles. Includes an automated evaluation framework with 100 generated questions.

## Group Members

| Name | Student ID |
|---|---|
| Himanshu Singh | 2024AA05104@wilp.bits-pilani.ac.in |
| Gaurav Singh | 2024aa05328@wilp.bits-pilani.ac.in |
| Siddhartha Deepak | 2024aa05237@wilp.bits-pilani.ac.in |
| Prachi Pal | 2024aa05102@wilp.bits-pilani.ac.in |
| Avanish Kumar Singh | 2024aa05353@wilp.bits-pilani.ac.in |

## Project Structure

```
Cursor-Testing/
├── ConAI_Assignment2_Grp139-V04.ipynb   # Main notebook (system + evaluation)
├── streamlit_app.py                      # Streamlit UI for interactive querying
├── fixed_urls.json                       # Fixed 200 Wikipedia URLs (JSON)
├── README.md                             # This file
└── rag_data/                             # Generated artifacts (created at runtime)
    ├── corpus.jsonl                      # Chunked corpus with metadata
    ├── embeddings.npy                    # Dense embeddings
    ├── faiss.index                       # FAISS vector index
    ├── questions_100.json                # Auto-generated evaluation questions
    ├── evaluation_results.csv            # Evaluation results table
    ├── metric_distributions.png          # Metric distribution plots
    └── report.html                       # HTML evaluation report
```

## Dependencies

The project requires Python 3.8+ and the following packages:

| Package | Purpose |
|---|---|
| `sentence-transformers` | Dense embeddings (`all-MiniLM-L6-v2`) |
| `faiss-cpu` | Vector similarity search index |
| `rank-bm25` | BM25 sparse keyword retrieval |
| `transformers` | LLM for answer generation (`google/flan-t5-base`) |
| `beautifulsoup4` | HTML text extraction from Wikipedia |
| `nltk` | Tokenization (`word_tokenize`) |
| `rouge-score` | ROUGE-L evaluation metric |
| `numpy` | Numerical operations |
| `pandas` | Data manipulation and results tables |
| `matplotlib` | Visualizations and plots |
| `requests` | HTTP requests to Wikipedia API |
| `scikit-learn` | Utility functions |
| `tqdm` | Progress bars |
| `psutil` | System information |
| `streamlit` | Interactive web UI |

## Prerequisites

| Requirement | Minimum Version | Notes |
|---|---|---|
| Python | 3.8+ | Tested with Python 3.10 |
| pip | 21.0+ | For installing packages |
| RAM | 8 GB | 16 GB recommended for smooth model loading |
| Disk Space | ~3 GB | For models, corpus, and indexes |
| Internet | Required (first run) | For downloading Wikipedia articles and HuggingFace models |

## Setup Instructions

### Step 1 : Clone or Download the Repository

```bash
git clone <repository-url>
cd Cursor-Testing
```

Or download and extract the ZIP, then open a terminal in the project folder.

### Step 2 : Create a Virtual Environment

**Windows (PowerShell):**

```powershell
python -m venv rag-env
rag-env\Scripts\Activate.ps1
```

> If you get an execution policy error, run:
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

**Windows (Command Prompt):**

```cmd
python -m venv rag-env
rag-env\Scripts\activate.bat
```

**Linux / macOS:**

```bash
python3 -m venv rag-env
source rag-env/bin/activate
```

### Step 3 : Install Dependencies

```bash
pip install --upgrade pip
pip install sentence-transformers faiss-cpu rank-bm25 transformers beautifulsoup4 nltk rouge-score numpy pandas matplotlib requests scikit-learn tqdm psutil streamlit
```

Alternatively, the notebook's Cell 2 installs everything automatically:

```bash
pip -q install sentence-transformers faiss-cpu rank-bm25 transformers wikipedia-api beautifulsoup4 nltk rouge-score bert-score scikit-learn pandas matplotlib reportlab tqdm
```

### Step 4 : Download NLTK Data

The notebook downloads this automatically. To do it manually:

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

### Step 5 : Verify Installation

```bash
python -c "import sentence_transformers, faiss, rank_bm25, transformers, streamlit; print('All packages OK')"
```

You should see `All packages OK` with no import errors.

## Configuration

Key parameters are defined in the notebook's configuration cell:

| Parameter | Value | Description |
|---|---|---|
| `EMBED_MODEL_NAME` | `sentence-transformers/all-MiniLM-L6-v2` | Sentence embedding model |
| `GEN_MODEL_NAME` | `google/flan-t5-base` | LLM for answer generation |
| `CHUNK_MIN_TOKENS` | 200 | Minimum chunk size (tokens) |
| `CHUNK_MAX_TOKENS` | 400 | Maximum chunk size (tokens) |
| `CHUNK_OVERLAP` | 50 | Overlap between consecutive chunks (tokens) |
| `DENSE_TOP_K` | 10 | Top-K results from dense retrieval |
| `SPARSE_TOP_K` | 10 | Top-K results from sparse retrieval |
| `RRF_K` | 60 | RRF smoothing constant |
| `RRF_TOP_N` | 6 | Final top-N chunks after RRF fusion |

## Run Instructions

### Option A : Run the Full System via Notebook

Open `ConAI_Assignment2_Grp139-V04.ipynb` in Jupyter Notebook / JupyterLab / VS Code / Cursor and **run all cells sequentially** (Kernel > Run All). The notebook performs:

| Cells | What Happens | Time Estimate |
|---|---|---|
| 1-3 | System info, install dependencies, imports & config | ~1 min |
| 4-5 | Define text cleaning, chunking, and Wikipedia fetch functions | instant |
| 6 | Build corpus: fetch 500 Wikipedia articles (200 fixed + 300 random), chunk text, save `corpus.jsonl` | ~15-25 min |
| 7-8 | Build BM25 sparse index + FAISS dense index, save `embeddings.npy` and `faiss.index` | ~5-10 min |
| 9-10 | Define retrieval & generation functions, run example query | ~1 min |
| 11 | Auto-generate 100 Q&A pairs, save `questions_100.json` | ~1 min |
| 12 | Run evaluation pipeline (`run_pipeline()`), save `evaluation_results.csv` | ~10-15 min |
| 13-14 | Summary report, metric plots, HTML report, additional metrics | ~1 min |
| 15-16 | Ablation study, error analysis, adversarial testing, confidence calibration | ~2 min |

> **Total estimated time (first run): ~35-55 minutes**
> Subsequent runs are faster because cached artifacts (`corpus.jsonl`, `faiss.index`, etc.) are reused.

### Option B : Run Only the Evaluation Pipeline

If the corpus and indexes have already been built (cells 1-11 completed), you can re-run evaluation independently by executing the cell containing:

```python
results_df = run_pipeline()
```

This will:
- Load the 100 evaluation questions
- Run dense retrieval, sparse retrieval, and RRF fusion for each question
- Generate answers using the LLM
- Compute all metrics (MRR, Precision@5, ROUGE-L, response time)
- Save results to `rag_data/evaluation_results.csv`
- Print average metric values

### Option C : Run the Streamlit Web App

The Streamlit app provides an interactive web interface for querying the RAG system.

**Prerequisite:** Run the notebook at least once so that `rag_data/` contains `corpus.jsonl`, `embeddings.npy`, and `faiss.index`.

**Launch the app:**

```bash
streamlit run streamlit_app.py
```

The app opens automatically in your browser at `http://localhost:8501`.

**App features (4 tabs):**

| Tab | Description |
|---|---|
| **Ask a Question** | Type a question, get an AI-generated answer with retrieved source chunks, relevance scores, and response time |
| **Corpus Explorer** | Browse and search all Wikipedia chunks in the knowledge base, filter by article title |
| **Evaluation Dashboard** | View summary metrics (MRR, Precision@5, ROUGE-L, etc.), ablation comparison, distribution charts, per-category breakdown |
| **About** | System architecture, evaluation metrics, and group information |

**Sidebar controls:**
- Dense top-K, Sparse top-K, RRF k, RRF top-N (adjust retrieval parameters in real time)
- Corpus stats and model information

**Sample queries that produce good answers:**

| Query | Expected Answer Topic |
|---|---|
| What causes cancer? | Tobacco, radiation, genetics, diet, infections |
| What is the capital of Japan? | Tokyo |
| What is blockchain technology used for? | Decentralized ledger, cryptocurrency, distributed records |
| What are the effects of climate change? | Rising temperatures, sea level rise, extreme weather |
| Who was Rabindranath Tagore? | Indian poet, Nobel Prize winner, national anthem composer |

## Troubleshooting

| Issue | Solution |
|---|---|
| `ModuleNotFoundError: No module named 'X'` | Ensure the virtual environment is activated and run `pip install X` |
| `IndexError: list index out of range` (Streamlit) | Re-run the notebook to regenerate `corpus.jsonl` and `faiss.index` -- the index and corpus must be from the same run |
| `ValueError: Fixed URL list must contain...` | The notebook handles this gracefully with a warning; URLs that fail the token filter are skipped |
| Streamlit won't start | Check that port 8501 is free: `streamlit run streamlit_app.py --server.port 8502` |
| Models download slowly | Set `HF_TOKEN` environment variable with a HuggingFace token for faster downloads |
| Out of memory | Close other applications; the embedding model + Flan-T5 require ~2-3 GB RAM |
| NLTK `punkt` not found | Run `python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"` |
| PowerShell execution policy error | Run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` |

## Evaluation Metrics

### Mandatory Metric
- **MRR (URL-level)**: Mean Reciprocal Rank at the document level. For each question, finds the rank of the first correct Wikipedia URL in the fused results. MRR = average of 1/rank across all 100 questions.

### Additional Custom Metrics
1. **Exact Match (EM)**: Strict correctness check -- 1 if normalized generated answer exactly matches normalized gold answer, 0 otherwise.
2. **Token F1**: Partial overlap metric balancing precision and recall at the token level. More forgiving for paraphrased answers.

### Other Metrics Computed
- Precision@5 (retrieval quality)
- ROUGE-L (answer quality)
- Dense-only MRR and Sparse-only MRR (for ablation)
- Response time per question
- Entity coverage (novel metric)
- Hallucination proxy rate (novel metric)

## Output Artifacts

After a full run, the `rag_data/` directory contains:

| File | Description |
|---|---|
| `corpus.jsonl` | Chunked corpus (chunk_id, url, title, text) |
| `embeddings.npy` | Dense embedding vectors |
| `faiss.index` | FAISS similarity search index |
| `questions_100.json` | 100 auto-generated evaluation Q&A pairs |
| `evaluation_results.csv` | Full results table with all metrics per question |
| `metric_distributions.png` | Histogram of MRR and ROUGE-L distributions |
| `report.html` | HTML report with summary metrics, sample results, additional metrics, and failure examples |

## Fixed 200 Wikipedia URLs

The fixed URL set is stored in `fixed_urls.json`. The first 200 URLs that pass the minimum token filter (>= 200 tokens) are used. The file contains buffer URLs to account for filtering losses. The fixed set covers diverse topics including:

- **Countries & Regions**: France, Japan, India, China, Brazil, United Kingdom, Germany, Australia, etc.
- **US States**: Texas, Hawaii, Alaska, Arizona, Colorado, etc.
- **Cities**: Paris, Tokyo, Rome, Beijing, Jakarta, Sydney, Barcelona, etc.
- **Sciences**: Computer Science, Chemistry, Physics, Biology, Mathematics, etc.
- **History**: World War I, World War II, Vietnam War, Holocaust, Cold War, Renaissance, etc.
- **Technology**: Blockchain, Cloud Computing, Artificial Intelligence, Machine Learning, etc.
- **Health & Medicine**: Cancer, HIV/AIDS, Diabetes, Malaria, Tuberculosis, etc.
- **Arts & Culture**: Jazz, Classical Music, Rock Music, Painting, Sculpture, etc.
- **Philosophy & Social Sciences**: Ethics, Epistemology, Psychology, Sociology, Economics, etc.
- **Geography & Nature**: Antarctica, Himalayas, Sahara, Great Barrier Reef, etc.
- **Organizations & Companies**: United Nations, Google, Boeing, IBM, Toyota, etc.

The complete list is available in [`fixed_urls.json`](fixed_urls.json).
