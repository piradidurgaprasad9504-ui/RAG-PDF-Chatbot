import os
import re
import io
import json
import hashlib
from typing import List, Dict, Any

import streamlit as st
import fitz
import numpy as np
import pytesseract
import faiss

from PIL import Image
from groq import Groq
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ============================================================
# 1. PAGE CONFIG + THEME
# ============================================================

st.set_page_config(
    page_title="RAG PDF Chatbot",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
   
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    --bg: #080b14;
    --glass: rgba(255,255,255,.055);
    --glass-hover: rgba(255,255,255,.09);
    --line: rgba(255,255,255,.12);
    --text: #f4f5fb;
    --muted: #a0a9bd;
    --purple: #a78bfa;
    --cyan: #67e8f9;
    --shadow: 0 20px 60px rgba(0,0,0,.28);
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at 12% 5%, rgba(139,92,246,.20), transparent 38%),
        radial-gradient(ellipse at 90% 12%, rgba(34,211,238,.12), transparent 34%),
        radial-gradient(ellipse at 50% 100%, rgba(99,102,241,.10), transparent 45%),
        var(--bg);
    color: var(--text);
}

/* Main layout */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1320px;
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    letter-spacing: -.035em;
    color: #fff;
}

/* Sidebar glass */
[data-testid="stSidebar"] {
    background: rgba(12,15,27,.72);
    backdrop-filter: blur(30px);
    -webkit-backdrop-filter: blur(30px);
    border-right: 1px solid var(--line);
}

[data-testid="stSidebar"] > div:first-child {
    background: transparent;
}

/* Hero panel */
.hero {
    position: relative;
    overflow: hidden;
    padding: 2rem 2.1rem;
    border: 1px solid rgba(255,255,255,.16);
    border-radius: 28px;
    background: linear-gradient(
        135deg,
        rgba(139,92,246,.19),
        rgba(255,255,255,.045) 48%,
        rgba(34,211,238,.10)
    );
    backdrop-filter: blur(28px) saturate(150%);
    -webkit-backdrop-filter: blur(28px) saturate(150%);
    box-shadow: var(--shadow), inset 0 1px 0 rgba(255,255,255,.12);
    animation: glassEnter .8s cubic-bezier(.2,.8,.2,1) both;
    margin-bottom: 1.5rem;
}

.hero::before {
    content: "";
    position: absolute;
    width: 240px;
    height: 240px;
    right: -80px;
    top: -130px;
    background: rgba(167,139,250,.20);
    filter: blur(65px);
    border-radius: 50%;
    pointer-events: none;
}

.hero-kicker {
    color: var(--cyan);
    font-size: .75rem;
    font-weight: 700;
    letter-spacing: .16em;
    text-transform: uppercase;
}

.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(2rem, 5vw, 3.1rem);
    font-weight: 700;
    margin: .4rem 0;
    line-height: 1.15;
    color: #fff;
}

.hero-sub {
    color: #c0c8d9;
    margin: 0;
    max-width: 720px;
    line-height: 1.7;
}

/* Metric glass cards */
.metric-card {
    position: relative;
    overflow: hidden;
    background: linear-gradient(
        145deg,
        rgba(255,255,255,.085),
        rgba(255,255,255,.025)
    );
    border: 1px solid rgba(255,255,255,.13);
    border-radius: 21px;
    padding: 19px;
    min-height: 100px;
    backdrop-filter: blur(24px);
    -webkit-backdrop-filter: blur(24px);
    box-shadow: 0 12px 35px rgba(0,0,0,.16),
                inset 0 1px 0 rgba(255,255,255,.10);
    transition: transform .3s ease, background .3s ease,
                border-color .3s ease, box-shadow .3s ease;
}

.metric-card:hover {
    transform: translateY(-5px);
    background: var(--glass-hover);
    border-color: rgba(167,139,250,.38);
    box-shadow: 0 18px 45px rgba(0,0,0,.25);
}

.metric-label {
    color: var(--muted);
    font-size: .78rem;
    font-weight: 500;
}

.metric-value {
    color: #fff;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.55rem;
    font-weight: 700;
    margin-top: 5px;
}

/* Buttons */
.stButton > button {
    min-height: 43px;
    border-radius: 15px;
    border: 1px solid rgba(255,255,255,.20);
    background: linear-gradient(
        120deg,
        rgba(139,92,246,.92),
        rgba(99,102,241,.88)
    );
    color: #fff;
    font-weight: 650;
    box-shadow: 0 8px 25px rgba(124,92,246,.20),
                inset 0 1px 0 rgba(255,255,255,.20);
    transition: all .25s cubic-bezier(.2,.8,.2,1);
}

.stButton > button:hover {
    transform: translateY(-2px);
    border-color: rgba(255,255,255,.35);
    box-shadow: 0 12px 30px rgba(124,92,246,.32);
    color: #fff;
}

.stButton > button:active {
    transform: scale(.97);
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background: rgba(255,255,255,.055);
    border: 1px solid rgba(255,255,255,.11);
    border-radius: 21px;
    padding: 1rem 1.15rem;
    margin-bottom: .85rem;
    backdrop-filter: blur(22px);
    -webkit-backdrop-filter: blur(22px);
    box-shadow: 0 10px 30px rgba(0,0,0,.12);
    animation: messageEnter .45s ease both;
}

/* Chat input */
[data-testid="stChatInput"] {
    border-radius: 20px;
}

[data-testid="stChatInput"] > div {
    background: rgba(255,255,255,.065);
    border: 1px solid rgba(255,255,255,.16);
    border-radius: 20px;
    backdrop-filter: blur(25px);
    -webkit-backdrop-filter: blur(25px);
    box-shadow: 0 10px 35px rgba(0,0,0,.18);
}

[data-testid="stChatInput"] textarea {
    color: #fff;
}

/* Upload area */
[data-testid="stFileUploader"] {
    background: rgba(255,255,255,.035);
    border: 1px solid rgba(255,255,255,.12);
    border-radius: 21px;
    padding: 13px;
    backdrop-filter: blur(20px);
    transition: border-color .25s ease, background .25s ease;
}

[data-testid="stFileUploader"]:hover {
    border-color: rgba(167,139,250,.45);
    background: rgba(255,255,255,.06);
}

/* Expanders */
[data-testid="stExpander"] {
    background: rgba(255,255,255,.035);
    border: 1px solid rgba(255,255,255,.11);
    border-radius: 17px;
    overflow: hidden;
    backdrop-filter: blur(18px);
    margin-bottom: .65rem;
}

[data-testid="stExpander"] summary {
    font-weight: 600;
}

/* Form controls */
.stTextInput input,
.stTextArea textarea,
.stSelectbox div[data-baseweb="select"] > div {
    background: rgba(255,255,255,.055);
    border: 1px solid rgba(255,255,255,.13);
    border-radius: 13px;
    color: #fff;
}

/* Source pill */
.source-pill {
    display: inline-block;
    padding: 5px 11px;
    border: 1px solid rgba(103,232,249,.24);
    border-radius: 999px;
    color: #a5f3fc;
    background: rgba(103,232,249,.07);
    font-size: .76rem;
    margin: 3px 4px 3px 0;
    backdrop-filter: blur(12px);
}

.small-muted {
    color: var(--muted);
    font-size: .82rem;
}

/* Smooth animations */
@keyframes glassEnter {
    from {
        opacity: 0;
        transform: translateY(16px) scale(.985);
        filter: blur(5px);
    }
    to {
        opacity: 1;
        transform: translateY(0) scale(1);
        filter: blur(0);
    }
}

@keyframes messageEnter {
    from {
        opacity: 0;
        transform: translateY(10px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

/* Selection */
::selection {
    background: rgba(167,139,250,.38);
    color: #fff;
}

/* Scrollbar */
::-webkit-scrollbar {
    width: 7px;
}

::-webkit-scrollbar-track {
    background: transparent;
}

::-webkit-scrollbar-thumb {
    background: rgba(167,139,250,.35);
    border-radius: 20px;
}

::-webkit-scrollbar-thumb:hover {
    background: rgba(167,139,250,.65);
}

/* Reduced motion accessibility */
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: .01ms !important;
        transition-duration: .01ms !important;
        scroll-behavior: auto !important;
    }
}

/* Mobile responsive */
@media (max-width: 768px) {
    .block-container {
        padding-top: 1rem;
    }

    .hero {
        padding: 1.35rem;
        border-radius: 21px;
    }

    .metric-card {
        padding: 14px;
        border-radius: 17px;
    }

    [data-testid="stChatMessage"] {
        padding: .8rem;
        border-radius: 17px;
    }
}
</style>
""",

    unsafe_allow_html=True,
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

GROQ_MODEL = "openai/gpt-oss-20b"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 6

if os.path.exists(r"C:\Program Files\Tesseract-OCR\tesseract.exe"):
    pytesseract.pytesseract.tesseract_cmd = (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    )

try:
    GROQ_API_KEY = st.secrets.get("GROQ_API_KEY", "")
except Exception:
    GROQ_API_KEY = ""

GROQ_API_KEY = GROQ_API_KEY or os.getenv("GROQ_API_KEY", "")
if not GROQ_API_KEY:
    st.error(
        "GROQ_API_KEY is missing. Add it to `.streamlit/secrets.toml` "
        "for local use or Streamlit Community Cloud Secrets."
    )
    st.stop()

client = Groq(api_key=GROQ_API_KEY)


# ============================================================
# 3. CACHED EMBEDDING MODEL
# ============================================================

@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL)


# ============================================================
# 4. PDF TEXT + IMAGE OCR EXTRACTION
# ============================================================

def extract_pdf_content(pdf_bytes: bytes) -> Dict[str, Any]:
    """Extract page text and OCR embedded images when useful."""
    document = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages = []
    total_images = 0
    ocr_pages = 0

    for page_number, page in enumerate(document, start=1):
        page_text = page.get_text("text") or ""
        image_text_parts = []

        image_list = page.get_images(full=True)
        total_images += len(image_list)

        # OCR the page rendering if normal text extraction is sparse.
        if len(page_text.strip()) < 40:
            try:
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                image = Image.open(io.BytesIO(pix.tobytes("png")))
                ocr_text = pytesseract.image_to_string(image)
                if ocr_text.strip():
                    image_text_parts.append(ocr_text)
                    ocr_pages += 1
            except Exception:
                pass

        # Also OCR embedded images on pages that already contain text.
        elif image_list:
            for image_info in image_list[:8]:
                try:
                    xref = image_info[0]
                    image_data = document.extract_image(xref)
                    image = Image.open(io.BytesIO(image_data["image"])).convert("RGB")
                    ocr_text = pytesseract.image_to_string(image)
                    if ocr_text.strip():
                        image_text_parts.append(ocr_text)
                except Exception:
                    continue

        combined = "\n".join(
            part for part in [page_text, *image_text_parts] if part.strip()
        )
        if combined.strip():
            pages.append(
                {
                    "page": page_number,
                    "text": combined.strip(),
                }
            )

    document.close()
    return {
        "pages": pages,
        "total_pages": len(pages),
        "total_images": total_images,
        "ocr_pages": ocr_pages,
    }


# ============================================================
# 5. CHUNKING
# ============================================================

def create_chunks(pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    for page_data in pages:
        page_number = page_data["page"]
        page_chunks = splitter.split_text(page_data["text"])
        for chunk_index, chunk_text in enumerate(page_chunks):
            cleaned = re.sub(r"\s+", " ", chunk_text).strip()
            if cleaned:
                chunks.append(
                    {
                        "text": cleaned,
                        "page": page_number,
                        "chunk_id": len(chunks),
                    }
                )
    return chunks


# ============================================================
# 6. FAISS + BM25 INDEX
# ============================================================

def tokenize(text: str) -> List[str]:
    return re.findall(r"\b[a-zA-Z0-9_'-]+\b", text.lower())


def build_retrieval_indexes(chunks: List[Dict[str, Any]], model):
    texts = [chunk["text"] for chunk in chunks]
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    tokenized_corpus = [tokenize(text) for text in texts]
    bm25 = BM25Okapi(tokenized_corpus)

    return index, bm25, embeddings.shape[1]


def reciprocal_rank_fusion(
    semantic_results: List[int],
    keyword_results: List[int],
    constant: int = 60,
) -> List[int]:
    scores = {}
    for ranking in [semantic_results, keyword_results]:
        for rank, item_index in enumerate(ranking):
            scores[item_index] = scores.get(item_index, 0) + 1 / (
                constant + rank + 1
            )
    return [
        item_index
        for item_index, _ in sorted(
            scores.items(), key=lambda pair: pair[1], reverse=True
        )
    ]


def retrieve_relevant_chunks(
    question: str,
    chunks: List[Dict[str, Any]],
    model,
    faiss_index,
    bm25,
    top_k: int = TOP_K,
) -> List[Dict[str, Any]]:
    query_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    search_k = min(max(top_k * 3, 12), len(chunks))
    _, semantic_indices = faiss_index.search(query_embedding, search_k)
    semantic_results = [
        int(i) for i in semantic_indices[0] if i >= 0
    ]

    bm25_scores = bm25.get_scores(tokenize(question))
    keyword_results = np.argsort(bm25_scores)[::-1][:search_k].tolist()

    fused = reciprocal_rank_fusion(semantic_results, keyword_results)
    selected = fused[:top_k]
    return [chunks[i] for i in selected]


# ============================================================
# 7. CONTEXT + CLAIM HELPERS
# ============================================================

def format_context(chunks: List[Dict[str, Any]]) -> str:
    blocks = []
    for item in chunks:
        blocks.append(f"[Page {item['page']}]\n{item['text']}")
    return "\n\n".join(blocks)


def split_answer_into_claims(answer: str) -> List[str]:
    without_sources = re.sub(r"\[Page\s+\d+\]", "", answer, flags=re.I)
    candidates = re.split(r"(?<=[.!?])\s+|\n+", without_sources)
    claims = []
    for candidate in candidates:
        cleaned = candidate.strip(" \t-*•")
        if len(cleaned) >= 18:
            claims.append(cleaned)
    return claims[:8]


def clean_model_json(raw_text: str):
    """Parse JSON even when the model adds fences or surrounding prose."""
    if not raw_text:
        raise ValueError("Empty verifier response")

    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    # Remove common model special-token wrappers without touching JSON content.
    cleaned = re.sub(r"<\|[^|]*\|>", "", cleaned).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Try the first JSON object or array contained in the response.
    object_start = cleaned.find("{")
    array_start = cleaned.find("[")
    starts = [position for position in [object_start, array_start] if position >= 0]
    if not starts:
        raise ValueError("No JSON object or array found")

    start = min(starts)
    for end in range(len(cleaned), start, -1):
        candidate = cleaned[start:end].strip()
        if candidate.endswith("}") or candidate.endswith("]"):
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                continue

    raise ValueError("Could not decode JSON response")


def normalize_verification_label(label: str) -> str:
    normalized = re.sub(r"[_-]+", " ", str(label).upper()).strip()
    normalized = re.sub(r"\s+", " ", normalized)

    aliases = {
        "SUPPORTED": "SUPPORTED",
        "CONTRADICTED": "CONTRADICTED",
        "NOT FOUND": "NOT FOUND",
        "NOTFOUND": "NOT FOUND",
        "UNCERTAIN": "UNCERTAIN",
    }
    return aliases.get(normalized, "UNCERTAIN")


def parse_verifier_fallback(raw_text: str, claim_count: int) -> Dict[int, Dict[str, str]]:
    """Accept common plain-text formats if JSON parsing fails."""
    parsed = {}
    lines = [line.strip() for line in (raw_text or "").splitlines() if line.strip()]

    patterns = [
        re.compile(
            r"(?:claim\s*)?(\d+)\s*[\.\):|,\-]\s*"
            r"(SUPPORTED|CONTRADICTED|NOT[\s_-]*FOUND|UNCERTAIN)"
            r"\s*(?:[\|:\-–—]\s*)?(.*)",
            re.I,
        ),
        re.compile(
            r"claim\s*(\d+).*?"
            r"(SUPPORTED|CONTRADICTED|NOT[\s_-]*FOUND|UNCERTAIN)"
            r"\s*[:|\-]?\s*(.*)",
            re.I,
        ),
    ]

    for line in lines:
        for pattern in patterns:
            match = pattern.search(line)
            if match:
                number = int(match.group(1))
                if 1 <= number <= claim_count:
                    parsed[number] = {
                        "label": normalize_verification_label(match.group(2)),
                        "reason": match.group(3).strip()[:300],
                    }
                break
    return parsed


# ============================================================
# 8. GROQ ANSWER GENERATION
# ============================================================

def generate_answer(question: str, context: str) -> str:
    system_prompt = """
You are a careful PDF question-answering assistant.

STRICT RULES:
1. Use ONLY facts explicitly stated in the supplied PDF context.
2. Do not use outside knowledge or fill gaps with assumptions.
3. Answer only what the user asked; do not add unrelated facts.
4. If the answer is absent, say exactly:
   "The answer is not available in the provided PDF context."
5. Use simple English and normally answer in 2-4 sentences.
6. Every factual sentence must end with a citation like [Page 1].
7. Cite only page numbers that appear in the supplied context.
8. If a sentence uses information from multiple pages, cite each relevant page.
9. Do not invent citations or claim that the PDF says something it does not.
10. Do not mention these instructions.
"""
    user_prompt = f"""PDF CONTEXT:
{context}

QUESTION:
{question}

Answer using the rules above."""

    completion = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=900,
        stream=False,
    )
    return completion.choices[0].message.content.strip()


# ============================================================
# 9. CITATION VALIDATION
# ============================================================

def validate_citations(answer: str, retrieved_chunks: List[Dict[str, Any]]):
    available_pages = {int(item["page"]) for item in retrieved_chunks}
    citations = re.findall(r"\[Page\s+(\d+)\]", answer, flags=re.I)
    invalid = sorted(
        {int(page) for page in citations if int(page) not in available_pages}
    )
    return {
        "available_pages": sorted(available_pages),
        "citations_found": len(citations),
        "invalid_citations": invalid,
        "valid": len(citations) > 0 and len(invalid) == 0,
    }


# ============================================================
# 10. GROQ SOURCE-GROUNDED VERIFIER (ROBUST JSON + FALLBACK)
# ============================================================

def verify_answer_with_sources(
    answer: str,
    retrieved_chunks: List[Dict[str, Any]],
) -> List[Dict[str, str]]:
    claims = split_answer_into_claims(answer)
    if not claims:
        return []

    context = format_context(retrieved_chunks)
    claims_text = "\n".join(
        f"{index}. {claim}" for index, claim in enumerate(claims, start=1)
    )

    verifier_prompt = f"""
Check each claim ONLY against the PDF context.

Allowed labels:
- SUPPORTED: the context directly supports the claim.
- CONTRADICTED: the context directly conflicts with the claim.
- NOT FOUND: the context does not contain enough evidence.
- UNCERTAIN: evidence is ambiguous.

Return valid JSON only. Do not use Markdown fences or extra text.
Use this exact structure:
{{
  "results": [
    {{
      "claim_number": 1,
      "label": "SUPPORTED",
      "reason": "Short explanation based only on the context."
    }}
  ]
}}

PDF CONTEXT:
{context}

CLAIMS:
{claims_text}
"""

    raw_response = ""
    parsed_results = {}

    try:
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a strict evidence verifier. "
                        "Return only valid JSON matching the requested schema."
                    ),
                },
                {"role": "user", "content": verifier_prompt},
            ],
            temperature=0,
            max_tokens=650,
            stream=False,
        )
        raw_response = completion.choices[0].message.content or ""

        try:
            data = clean_model_json(raw_response)
            if isinstance(data, list):
                result_items = data
            elif isinstance(data, dict):
                result_items = data.get("results", data.get("claims", []))
                if not result_items and "claim_number" in data:
                    result_items = [data]
            else:
                result_items = []

            for item in result_items:
                if not isinstance(item, dict):
                    continue
                number = item.get(
                    "claim_number",
                    item.get("claim", item.get("number")),
                )
                try:
                    number = int(number)
                except (TypeError, ValueError):
                    continue
                if 1 <= number <= len(claims):
                    parsed_results[number] = {
                        "label": normalize_verification_label(
                            item.get("label", item.get("status", "UNCERTAIN"))
                        ),
                        "reason": str(
                            item.get("reason", item.get("evidence", ""))
                        ).strip()[:300],
                    }

        except Exception:
            parsed_results = parse_verifier_fallback(
                raw_response, len(claims)
            )

    except Exception as error:
        error_message = str(error)[:180]
        return [
            {
                "claim": claim,
                "label": "UNCERTAIN",
                "reason": f"Verifier request failed: {error_message}",
            }
            for claim in claims
        ]

    results = []
    for index, claim in enumerate(claims, start=1):
        item = parsed_results.get(index)
        if item:
            results.append(
                {
                    "claim": claim,
                    "label": item["label"],
                    "reason": item["reason"] or "No explanation returned.",
                }
            )
        else:
            diagnostic = re.sub(r"\s+", " ", raw_response).strip()[:180]
            reason = (
                f"Verifier response could not be matched to this claim. "
                f"Response preview: {diagnostic}"
                if diagnostic
                else "Verifier did not return a result for this claim."
            )
            results.append(
                {
                    "claim": claim,
                    "label": "UNCERTAIN",
                    "reason": reason,
                }
            )
    return results


# ============================================================
# 11. SESSION STATE
# ============================================================

DEFAULTS = {
    "messages": [],
    "chunks": [],
    "faiss_index": None,
    "bm25": None,
    "pdf_name": None,
    "pdf_hash": None,
    "pdf_stats": {},
    "embedding_dim": None,
    "last_sources": [],
}
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# 12. SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown("## 📚 RAG PDF Chatbot")
    st.caption("Ask questions from your own PDF documents.")
    st.divider()

    uploaded_file = st.file_uploader(
        "Upload a PDF",
        type=["pdf"],
        help="Upload a PDF to extract text and answer questions from it.",
    )

    if uploaded_file is not None:
        pdf_bytes = uploaded_file.getvalue()
        current_hash = hashlib.sha256(pdf_bytes).hexdigest()

        if current_hash != st.session_state.pdf_hash:
            with st.spinner("Reading PDF, extracting text and building search indexes..."):
                try:
                    extracted = extract_pdf_content(pdf_bytes)
                    chunks = create_chunks(extracted["pages"])

                    if not chunks:
                        st.error(
                            "No readable text was found. This PDF may be scanned "
                            "or protected. Try another PDF."
                        )
                    else:
                        embedding_model = load_embedding_model()
                        faiss_index, bm25, embedding_dim = build_retrieval_indexes(
                            chunks, embedding_model
                        )

                        st.session_state.chunks = chunks
                        st.session_state.faiss_index = faiss_index
                        st.session_state.bm25 = bm25
                        st.session_state.pdf_name = uploaded_file.name
                        st.session_state.pdf_hash = current_hash
                        st.session_state.embedding_dim = embedding_dim
                        st.session_state.pdf_stats = {
                            "pages": extracted["total_pages"],
                            "images": extracted["total_images"],
                            "ocr_pages": extracted["ocr_pages"],
                            "chunks": len(chunks),
                            "vectors": faiss_index.ntotal,
                        }
                        st.session_state.messages = []
                        st.session_state.last_sources = []
                        st.success("PDF indexed successfully.")
                except Exception as error:
                    st.error(f"Could not process this PDF: {error}")

    if st.session_state.pdf_name:
        st.divider()
        st.markdown("**Current document**")
        st.write(f"📄 {st.session_state.pdf_name}")
        stats = st.session_state.pdf_stats
        st.caption(
            f"{stats.get('pages', 0)} pages · "
            f"{stats.get('chunks', 0)} chunks · "
            f"{stats.get('images', 0)} images · "
            f"{stats.get('ocr_pages', 0)} OCR pages"
        )

        if st.button("🗑️ Clear document and chat", use_container_width=True):
            for key, value in DEFAULTS.items():
                st.session_state[key] = value
            st.rerun()

    st.divider()
    st.markdown("**Settings**")
    st.caption(f"LLM: `{GROQ_MODEL}`")
    st.caption(f"Embeddings: `{EMBEDDING_MODEL}`")
    st.caption("Retrieval: FAISS + BM25 + RRF")
    st.caption("Verification is an AI-based evidence check, not a guarantee.")


# ============================================================
# 13. MAIN UI
# ============================================================

st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">AI-powered document assistant</div>
        <div class="hero-title">Chat with your PDFs.</div>
        <p class="hero-sub">
            Upload a document, ask questions in natural language, and get
            answers grounded in the PDF with page-level citations.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if st.session_state.pdf_name:
    stats = st.session_state.pdf_stats
    metric_cols = st.columns(4)
    metric_data = [
        ("Pages indexed", stats.get("pages", 0)),
        ("Text chunks", stats.get("chunks", 0)),
        ("FAISS vectors", stats.get("vectors", 0)),
        ("Embedding size", st.session_state.embedding_dim or 0),
    ]
    for column, (label, value) in zip(metric_cols, metric_data):
        with column:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    st.write("")

if not st.session_state.pdf_name:
    st.info("Upload a PDF from the left sidebar to get started.")
    st.markdown(
        """
        **What this chatbot does**
        - Extracts PDF text and uses OCR when needed.
        - Combines semantic search (FAISS) and keyword search (BM25).
        - Generates answers with Groq.
        - Adds page citations and checks answer claims against retrieved sources.
        """
    )


# ============================================================
# 14. CHAT HISTORY DISPLAY
# ============================================================

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("verification"):
            with st.expander("🔎 Answer verification", expanded=False):
                st.caption(
                    "AI-based evidence check against retrieved PDF passages. "
                    "Treat UNCERTAIN results as requiring manual review."
                )
                for item in message["verification"]:
                    st.markdown(f"**{item['label']}** — {item['claim']}")
                    if item.get("reason"):
                        st.caption(item["reason"])

        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("📖 Retrieved PDF sources", expanded=False):
                for source in message["sources"]:
                    st.markdown(
                        f"**Page {source['page']}**  \n{source['text']}"
                    )
# ============================================================
# 15. CHAT INPUT + ANSWERING
# ============================================================

col1, col2 = st.columns([1, 1])

with col1:
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.last_sources = []
        st.rerun()

with col2:
    verify_enabled = st.checkbox(
        "Enable answer verification",
        value=True,
        help="When enabled, Groq checks answer claims against retrieved PDF passages."
    )

question = st.chat_input(
    "Ask a question about your PDF...",
    disabled=not bool(st.session_state.pdf_name),
)

if question:
    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            embedding_model = load_embedding_model()

            with st.spinner("Searching your PDF..."):
                retrieved_chunks = retrieve_relevant_chunks(
                    question=question,
                    chunks=st.session_state.chunks,
                    model=embedding_model,
                    faiss_index=st.session_state.faiss_index,
                    bm25=st.session_state.bm25,
                    top_k=TOP_K,
                )

                context = format_context(retrieved_chunks)

            with st.spinner("Generating a source-grounded answer..."):
                answer = generate_answer(question, context)

            st.markdown(answer)

            citation_check = validate_citations(
                answer, retrieved_chunks
            )

            if not citation_check["valid"]:
                st.warning(
                    "Citation check: some citations may be missing or may not "
                    "match the retrieved passages."
                )

            # Optional answer verification
            verification = []

            if verify_enabled:
                with st.spinner(
                    "Checking answer claims against PDF sources..."
                ):
                    verification = verify_answer_with_sources(
                        answer, retrieved_chunks
                    )

                with st.expander(
                    "🔎 Answer verification",
                    expanded=False
                ):
                    st.caption(
                        "This is an AI-based evidence check, not a guarantee. "
                        "Review the cited PDF pages for important decisions."
                    )

                    if not verification:
                        st.write(
                            "No separate factual claims were available to verify."
                        )

                    for item in verification:
                        st.markdown(
                            f"**{item['label']}** — {item['claim']}"
                        )
                        st.caption(item["reason"])

            else:
                st.caption("Answer verification skipped.")

            # Retrieved PDF sources
            with st.expander(
                "📖 Retrieved PDF sources",
                expanded=False
            ):
                for source in retrieved_chunks:
                    st.markdown(
                        f"**Page {source['page']}**  \n{source['text']}"
                    )
                    st.divider()

            # Save assistant response
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "verification": verification,
                    "sources": retrieved_chunks,
                }
            )

            st.session_state.last_sources = retrieved_chunks

        except Exception as error:
            error_text = f"Something went wrong: {error}"
            st.error(error_text)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": error_text,
                }
            )
