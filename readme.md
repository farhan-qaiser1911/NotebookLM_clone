# Grounded Studio — Source-Grounded NotebookLM Prototype

A single-app, production-quality Streamlit prototype inspired by **NotebookLM** that operates as a strictly source-grounded AI agent powered by **`gemini-3.8-flash`** via the official **`google-genai`** Python SDK.

Every summary takeaway, follow-up answer, quiz question, explanation, and podcast dialogue line is derived strictly from your uploaded or pasted sources with explicit citations—and zero hallucination.

## Features

1. **Source Management (Sidebar)**
   - Upload multiple `.pdf`, `.txt`, `.md`, and `.docx` files or paste raw text directly.
   - Automatic text cleaning, page/section segmentation (`[Page N]` / `[Section N]`), word and character counts, deduplication, individual source removal, and full workspace reset.
   - Graceful handling of empty, corrupted, binary, image-only, or password-protected PDF files.
   - Automatic invalidation of stale summaries, quizzes, and audio overviews whenever sources change.

2. **Source-Grounded Summary & Follow-Up Q&A**
   - Configurable depth (`Brief`, `Standard`, `Detailed`) producing an **Executive Overview**, **Key Themes & Takeaways**, and **Notable Details** with inline citations and supporting excerpts.
   - Downloadable Markdown summary export (`.md`).
   - Built-in grounded follow-up Q&A that refuses explicitly when the sources lack the answer.

3. **Interactive Quiz**
   - Configurable question count (`5–10`) and difficulty (`Easy`, `Medium`, `Hard`) enforced through Pydantic structured output schemas (`GroundedQuiz`).
   - Interactive multiple-choice form with live scoring, accuracy metrics, grounded explanations, verbatim supporting quotes, source citations, and quiz retake support.

4. **Audio Overview (Podcast Style)**
   - Two-step pipeline:
     1. `gemini-3.8-flash` generates a strictly source-grounded two-host conversational script (`AudioOverviewScript`) with per-turn citations and zero invented anecdotes.
     2. `edge-tts` synthesizes distinct neural host voices into a playable `.mp3` played inline via `st.audio()` with download buttons for both audio and Markdown transcript.
   - Automatic fallback to `gTTS` if `edge-tts` is unavailable, and graceful transcript-only fallback if all TTS services fail.


## Prerequisites

- **Python 3.10+**
- A valid **Google Gemini API key** (`GEMINI_API_KEY`)
- Active internet connection (for Gemini API calls and `edge-tts` / `gTTS` audio synthesis)


## Setup & Installation

### 1. Create and Activate a Virtual Environment

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure `GEMINI_API_KEY`

Create a `.env` file in the same directory as `app.py`:

```env
GEMINI_API_KEY=your_actual_gemini_api_key_here
```

Alternatively, export it directly in your shell:

```bash
# macOS / Linux
export GEMINI_API_KEY="your_actual_gemini_api_key_here"

# Windows (PowerShell)
$env:GEMINI_API_KEY="your_actual_gemini_api_key_here"
```

You can also enter or override the key at runtime via the masked **API Configuration** panel in the Streamlit sidebar. Never commit `.env` files or hardcode credentials.


## Running the Application

```bash
streamlit run app.py
```

Streamlit will open the app in your browser at `http://localhost:8501`.


## Architecture Overview

`app.py` is structured into six single-responsibility layers:

| Layer | Responsibility | Key Components |
| :--- | :--- | :--- |
| **1. Configuration & Prompts** | Model settings, depth/difficulty/voice presets, closed-world system instructions | `DEFAULT_MODEL`, `REFUSAL_MESSAGE`, `SYSTEM_GROUNDING_INSTRUCTION` |
| **2. Schemas & Models** | Domain models and Pydantic v2 structured output contracts | `SourceDocument`, `GroundedSummary`, `GroundedAnswer`, `GroundedQuiz`, `AudioOverviewScript` |
| **3. Document Parsing** | Multi-format extraction, cleaning, page/section chunking, fingerprinting | `extract_source_document`, `parse_pdf_bytes`, `parse_docx_bytes`, `build_grounded_corpus` |
| **4. Grounded Gemini Agent** | Cached `google-genai` client, structured calls, HTTP/network error handling | `get_genai_client`, `GroundedNotebookAgent` |
| **5. Audio (TTS) Pipeline** | Async-safe `edge-tts` synthesis, ID3 stripping, `gTTS` and transcript fallbacks | `synthesize_podcast_audio`, `_synthesize_edge_tts_async`, `_synthesize_with_gtts` |
| **6. Streamlit UI & State** | Session state persistence, source-change invalidation, tabs and interactive forms | `init_session_state`, `sync_sources_fingerprint`, `render_sidebar`, `render_*_tab` |

### Strict Grounding Policy

- **Closed-World System Instruction:** Prohibits external facts, assumptions, and fabricated anecdotes across all tasks.
- **Citation Anchoring:** Uploaded documents are segmented with explicit `[Page N]` (PDF) or `[Section N]` (TXT/MD/DOCX) headers before being sent to Gemini.
- **Deterministic Refusal:** When sources lack the required information, the agent sets `sufficient_information=False` and displays:
  > *"The provided sources do not contain sufficient information for this."*


## Troubleshooting

- **Missing or Invalid API Key (`401` / `403`):** Verify `GEMINI_API_KEY` is set in `.env` or your shell environment (without surrounding quotes or extra spaces), or test a fresh key in the sidebar **API Configuration** panel.
- **Rate Limit Errors (`429`):** Wait a few seconds before retrying, or reduce request frequency when regenerating large quizzes or deep-dive scripts.
- **PDF Shows "No extractable text":** The PDF is likely a scanned image without an embedded text layer. Run OCR on the PDF first or paste the text directly into the sidebar.
- **Encrypted PDF Error:** Password-protected PDFs cannot be decrypted automatically. Export an unlocked copy before uploading.
- **Audio Synthesis Fails (`edge-tts` / `gTTS`):** Both TTS libraries require outbound internet access. If `edge-tts` encounters a temporary service or firewall issue, the app automatically falls back to `gTTS`; if both fail, the full grounded transcript remains visible and downloadable.
- **Outputs Disappear After Uploading/Removing a File:** This is intentional—changing the loaded sources automatically resets previously generated summaries, quizzes, and audio overviews so outputs always match the active source set.
