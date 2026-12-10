# Doc2Bot RAG — Intelligent Document-to-Chatbot Pipeline with Visualization

An end-to-end multimodal **Document-to-Chatbot RAG** system built for the **CCAC Oil & Gas Methane Partnership (OGMP)** Technical Guidance corpus (`TGD1`–`TGD9` + `Appendix A`). The pipeline ingests complex technical PDFs containing prose, multi-page/merged tables, and engineering diagrams, benchmarks multiple chunking strategies with interactive visualizations, and serves a grounded citation-backed chatbot via FastAPI.

**Author:** Abdul Razith E (`HCLTFP2197188`)  

---

## Architecture Overview

1. **Ingestion & Deduplication (`pipeline/ingestion/manifest.py`)**
   * SQLite registry (`data/manifest.db`) tracking SHA-256 hashes, page counts, and document status (`Processed`, `Processing`, `Failed`).
2. **Layout-Aware Multimodal Extraction (`pipeline/extraction/`)**
   * **Tables (`tables.py`):** Structured extraction via `pdfplumber` with bounding-box coordinates.
   * **Figures (`figures.py`):** Composite vector + raster diagram clustering and cropping via `PyMuPDF`, paired with nearby captions.
   * **Prose (`text.py`):** Masks table and figure bounding boxes before reading text to prevent cross-modality contamination.
   * **OCR Fallback (`ocr.py`):** Automatic Tesseract OCR when a page yields fewer than 50 native characters.
3. **Normalization (`pipeline/normalization/`)**
   * Merges multi-page split tables, forward-fills merged cells, preserves blank templates, sanitizes prose, and supports optional Gemini VLM diagram enrichment (`vlm_cache.json`).
4. **Multi-Strategy & Modality-Aware Chunking (`pipeline/chunking/`)**
   * Compares **Fixed-Size**, **Recursive** (selected as winning strategy for the chatbot), and **Semantic** text chunkers alongside **Table-aware** and **Image-aware** chunkers.
5. **Local CPU Vector Indexing (`pipeline/indexing/faiss_store.py`)**
   * Encodes chunks locally using `BAAI/bge-small-en-v1.5` (384-dim, L2-normalized) and persists FAISS `IndexFlatIP` indices (`faiss_fixed`, `faiss_recursive`, `faiss_semantic`).
6. **Grounded RAG & Web UI (`pipeline/rag/`, `app/`, `frontend/`)**
   * FastAPI backend + 4-tab Vanilla HTML/CSS/JS UI with `☰` slide-out navigation, interactive **Plotly.js** chunk analytics, structured HTML table rendering in both Extraction Inspector and Chunk Explorer, bottom-docked RAG Chatbot, `0.45` similarity thresholding, strict abstention, highlighted key values + `[Filename, p. X]` citation pills, and multi-key Gemini rotation (`GeminiKeyRotator`) with extractive fallback.

---

## Corpus Summary

* **Documents:** 10 OGMP Technical Guidance PDFs (`141` pages, `374,776` extracted characters)
* **Extracted Modalities:** `35` normalized tables (`1` blank template preserved) and `60` composite figures
* **Chunk Counts:** `208` Fixed / `272` Recursive / `255` Semantic / `40` Table / `60` Image (`382` total vectors in `faiss_recursive`)

---

## Project Structure

```text
Doc2Bot_RAG/
├── app/
│   ├── config.py                     # Pydantic settings & canonical paths
│   ├── main.py                       # FastAPI REST endpoints & static UI serving
│   ├── pipeline_runner.py            # End-to-end runner for newly uploaded PDFs
│   └── schemas/models.py             # Pydantic v2 API request/response models
├── pipeline/
│   ├── ingestion/                    # SQLite manifest & SHA-256 deduplication
│   ├── extraction/                   # OCR, tables, figures, masked prose extraction
│   ├── normalization/                # Table merging, text cleaning, VLM cache
│   ├── chunking/                     # Fixed, Recursive, Semantic, Table & Image chunkers
│   ├── indexing/                     # bge-small-en-v1.5 + FAISS IndexFlatIP store
│   ├── rag/                          # GeminiKeyRotator & grounded RAGEngine
│   └── utils/                        # Structured logging
├── scripts/                          # Offline CLI batch runners (ingest → build_indices)
├── frontend/                         # 4-tab web UI (HTML, CSS, JS, Plotly.js)
├── data/                             # Pre-processed corpus, extracted figures, chunks & FAISS indices
├── Intelligent_Doc2Bot_Ppt.pptx      # Project presentation
├── .env.example                      # Environment variable template
└── requirements.txt                  # Python dependencies
```

---

## Setup & Usage

### 1. Clone & Install Dependencies
```cmd
git clone [https://github.com/razithabdul506-arch/Doc2Bot_RAG.git](https://github.com/razithabdul506-arch/Doc2Bot_RAG.git)
cd Doc2Bot_RAG
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Environment
Copy `.env.example` to `.env` and add your Gemini API key(s) and local Tesseract path:
```env
GEMINI_API_KEYS=your_key_1,your_key_2
GEMINI_MODEL=gemini-3.5-flash-lite
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
OCR_CHAR_THRESHOLD=50
LOG_LEVEL=INFO
```

### 3. Start the Web Application
Pre-processed `data/` and FAISS indices are already included in the repository, so you can launch the app directly:
```cmd
uvicorn app.main:app --reload --port 8001
```
Open **http://127.0.0.1:8001/** in your browser (API docs at **http://127.0.0.1:8001/docs**).

### 4. (Optional) Re-Run the Offline Batch Pipeline
If you add new PDFs to `data/raw/` and want to rebuild from scratch:
```cmd
python scripts\ingest_corpus.py
python scripts\extract_corpus.py
python scripts\normalize_corpus.py --skip-vlm
python scripts\chunk_corpus.py
python scripts\build_indices.py
```
*(Omit `--skip-vlm` if you want Gemini Vision enrichment on extracted figures.)*
