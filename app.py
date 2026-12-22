import streamlit as st
import fitz
import re
import pytesseract
import io
import faiss
import numpy as np
from groq import Groq
import os
import hashlib

from PIL import Image
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ============================================================
# 1. CONFIGURATION
# ============================================================

if os.path.exists(r"C:\Program Files\Tesseract-OCR\tesseract.exe"):
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

LLM_MODEL = "openai/gpt-oss-20b"
client = Groq(api_key=st.secrets["GROQ_API_KEY"])
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

ANSWER_OPTIONS = {
    "temperature": 0,
    "num_ctx": 2048,
    "num_batch": 32,
    "num_predict": 180,
    "num_thread": 4,
}
REWRITE_OPTIONS = {
    "temperature": 0,
    "num_ctx": 1024,
    "num_batch": 32,
    "num_predict": 70,
    "num_thread": 4,
}
VERIFY_OPTIONS = {
    "temperature": 0,
    "num_ctx": 1024,
    "num_batch": 32,
    "num_predict": 100,
    "num_thread": 4,
}

st.set_page_config(page_title="RAG PDF Chatbot", page_icon="📚", layout="wide")
st.title("📚 RAG PDF Chatbot")
st.write(
    "Upload a PDF and ask questions using AI. Supports OCR, conversational memory, "
    "hybrid search, page citations and optional source-grounded verification."
)

# ============================================================
# 2. TEXT UTILITIES
# ============================================================

ORDINAL_MAP = {
    "first": 1, "1st": 1, "second": 2, "2nd": 2,
    "third": 3, "3rd": 3, "fourth": 4, "4th": 4,
    "fifth": 5, "5th": 5, "sixth": 6, "6th": 6,
    "seventh": 7, "7th": 7, "eighth": 8, "8th": 8,
    "ninth": 9, "9th": 9, "tenth": 10, "10th": 10,
}
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "which", "who",
    "when", "where", "why", "how", "do", "does", "did", "can", "could",
    "would", "should", "will", "shall", "may", "might", "must", "of", "in",
    "on", "at", "to", "for", "from", "with", "by", "about", "and", "or",
    "but", "as", "it", "its", "this", "that", "these", "those", "be", "been",
    "being", "have", "has", "had", "i", "you", "we", "they", "he", "she",
    "me", "my", "your", "our", "their", "explain", "describe", "tell", "give",
    "please", "used", "use",
}


def tokenize_text(text):
    return [
        token for token in re.findall(r"\b[a-zA-Z0-9]+\b", str(text).lower())
        if token not in STOPWORDS
    ]


def get_ordinal_number(question):
    question = question.lower()
    for word, number in ORDINAL_MAP.items():
        if re.search(rf"\b{re.escape(word)}\b", question):
            return number
    return None

# ============================================================
# 3. CACHED MODELS
# ============================================================

@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL)

# ============================================================
# 4. PDF EXTRACTION + OCR
# ============================================================

@st.cache_data(show_spinner="Extracting PDF text and performing OCR...")
def extract_pdf_content(pdf_bytes):
    document = fitz.open(stream=pdf_bytes, filetype="pdf")
    page_contents, image_records = [], []

    for page_number, page in enumerate(document, start=1):
        page_text = page.get_text("text") or ""
        for image_number, image_info in enumerate(page.get_images(full=True), start=1):
            try:
                image_bytes = document.extract_image(image_info[0])["image"]
                pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                ocr_text = pytesseract.image_to_string(pil_image, lang="eng").strip()
                caption = f"Page {page_number} - Image {image_number}"
                image_records.append((caption, image_bytes, ocr_text))
                if ocr_text:
                    page_text += f"\n\n--- OCR Text: {caption} ---\n{ocr_text}"
            except Exception as error:
                image_records.append((f"Page {page_number} - Image {image_number}", None, str(error)))
        page_contents.append({"page": page_number, "text": page_text})

    document.close()
    return page_contents, image_records

# ============================================================
# 5. CHUNKING
# ============================================================

def create_chunks(page_contents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    page_chunks = []
    for page in page_contents:
        for chunk in splitter.split_text(page["text"]):
            if chunk.strip():
                page_chunks.append({"page": page["page"], "text": chunk.strip()})
    return page_chunks


@st.cache_data(show_spinner=False)
def cached_create_chunks(page_contents):
    return create_chunks(page_contents)

# ============================================================
# 6. FAISS + BM25 DATABASES
# ============================================================

@st.cache_resource(show_spinner="Creating semantic search index...")
def create_vector_database(chunks_tuple):
    model = load_embedding_model()
    embeddings = model.encode(
        list(chunks_tuple), convert_to_numpy=True, show_progress_bar=True,
        normalize_embeddings=True,
    )
    embeddings = np.asarray(embeddings, dtype="float32")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


@st.cache_resource(show_spinner=False)
def create_bm25_index(chunks_tuple):
    tokenized_chunks = [tokenize_text(chunk) for chunk in chunks_tuple]
    return BM25Okapi(tokenized_chunks)


@st.cache_resource(show_spinner=False)
def cached_build_databases(pdf_id, chunks_tuple):
    return create_vector_database(chunks_tuple), create_bm25_index(chunks_tuple)

# ============================================================
# 7. HYBRID SEARCH: FAISS + BM25 + RRF
# ============================================================

def hybrid_search(query, faiss_index, bm25_index, chunks, top_k=5):
    if not chunks:
        return []
    candidate_k = min(20, len(chunks))
    model = load_embedding_model()
    query_embedding = model.encode(
        [query], convert_to_numpy=True, normalize_embeddings=True
    )
    query_embedding = np.asarray(query_embedding, dtype="float32")
    similarities, semantic_indices = faiss_index.search(query_embedding, candidate_k)

    semantic_ranks = {
        int(index): rank + 1
        for rank, index in enumerate(semantic_indices[0]) if index >= 0
    }
    bm25_scores = bm25_index.get_scores(tokenize_text(query))
    keyword_indices = np.argsort(bm25_scores)[::-1][:candidate_k]
    keyword_ranks = {
        int(index): rank + 1
        for rank, index in enumerate(keyword_indices) if bm25_scores[index] > 0
    }

    # Reciprocal Rank Fusion combines semantic and keyword rankings.
    rrf_scores = {}
    for index in set(semantic_ranks) | set(keyword_ranks):
        score = 0.0
        if index in semantic_ranks:
            score += 1.0 / (60 + semantic_ranks[index])
        if index in keyword_ranks:
            score += 1.0 / (60 + keyword_ranks[index])
        rrf_scores[index] = score

    ranked_indices = sorted(rrf_scores, key=rrf_scores.get, reverse=True)
    return [
        {
            "chunk_index": index,
            "text": chunks[index],
            "rrf_score": rrf_scores[index],
            "semantic_rank": semantic_ranks.get(index),
            "keyword_rank": keyword_ranks.get(index),
        }
        for index in ranked_indices[:top_k]
    ]

# ============================================================
# 8. EXACT APPLICATION LIST EXTRACTION
# ============================================================

def extract_application_lists(page_chunks):
    application_lists = []
    for chunk_index, source in enumerate(page_chunks):
        text = source["text"]
        lower_text = text.lower()
        if "specific examples" not in lower_text or "used today" not in lower_text:
            continue
        if not re.search(r"[•●▪◦]", text):
            continue
        parts = re.split(r"[•●▪◦]\s*", text)
        items = [part.strip() for part in parts[1:] if part.strip()]
        if len(items) >= 2:
            application_lists.append({
                "page": source["page"], "chunk_index": chunk_index,
                "items": items, "source_text": text,
            })
    return application_lists


def is_applications_question(question):
    question = question.lower()
    return "application" in question and any(
        phrase in question for phrase in ["what are", "list", "which are"]
    )


def is_ordinal_application_question(question):
    return (
        get_ordinal_number(question) is not None
        and re.search(r"\b(applications?|examples?|items?)\b", question.lower()) is not None
    )

# ============================================================
# 9. INVENTION QUESTION CHECK
# ============================================================

def is_who_invented_question(question):
    question = question.lower().strip()
    return bool(
        re.search(r"\bwho\s+(?:first\s+)?invented\b", question)
        or re.search(r"\bwho\s+(?:is|was)\s+the\s+inventor\b", question)
    )


def has_direct_invention_evidence(retrieved_chunks):
    patterns = [
        r"\binvented\s+by\b", r"\binventor\b", r"\bdeveloped\s+by\b",
        r"\bcreated\s+by\b", r"\bintroduced\s+by\b", r"\bproposed\s+by\b",
        r"\bpioneered\s+by\b", r"\bfirst\s+proposed\b", r"\bfirst\s+introduced\b",
        r"\bdesigned\s+by\b",
    ]
    source_text = " ".join(item.get("text", "") for item in retrieved_chunks).lower()
    return any(re.search(pattern, source_text) for pattern in patterns)

# ============================================================
# 10. CITATION ASSIGNMENT + VALIDATION
# ============================================================

def split_answer_sentences(answer):
    """Split prose into sentences while keeping bullet/numbered lines readable."""
    output = []
    for line in answer.splitlines():
        stripped = line.strip()
        if not stripped:
            output.append("")
            continue
        # Keep headings and short list labels intact; split long prose lines.
        if stripped.endswith(":") and len(stripped.split()) <= 10:
            output.append(stripped)
        else:
            pieces = re.split(r"(?<=[.!?])\s+", stripped)
            output.extend(piece.strip() for piece in pieces if piece.strip())
    return output


def best_page_for_sentence(sentence, retrieved_chunks):
    sentence_terms = {t for t in tokenize_text(sentence) if len(t) > 2}
    if len(sentence_terms) < 2:
        return None
    page_terms = {}
    for source in retrieved_chunks:
        page = str(source["page"])
        page_terms.setdefault(page, set()).update(
            t for t in tokenize_text(source.get("text", "")) if len(t) > 2
        )
    scores = []
    for page, terms in page_terms.items():
        overlap = sentence_terms & terms
        score = len(overlap) / max(1, len(sentence_terms))
        scores.append((score, len(overlap), page))
    if not scores:
        return None
    score, overlap_count, page = max(scores)
    return page if overlap_count >= 2 and score >= 0.12 else None


def add_missing_citations(answer, retrieved_chunks):
    """Attach a likely retrieved page to each uncited factual sentence.

    Lexical overlap is a citation aid only. It cannot prove that a source entails
    a claim, so the UI explicitly describes citation validation as page checking.
    """
    if not answer or not retrieved_chunks:
        return answer
    valid_pages = {str(source["page"]) for source in retrieved_chunks}
    lines = split_answer_sentences(answer)
    updated = []
    for line in lines:
        if not line:
            updated.append(line)
            continue
        existing = re.findall(r"\[Page\s+(\d+)\]", line, flags=re.IGNORECASE)
        if existing:
            # Remove citations to pages that were not retrieved.
            line = re.sub(
                r"\s*\[Page\s+(\d+)\]",
                lambda match: match.group(0) if match.group(1) in valid_pages else "",
                line,
                flags=re.IGNORECASE,
            ).strip()
            if re.search(r"\[Page\s+\d+\]", line, flags=re.IGNORECASE):
                updated.append(line)
                continue
        if len(tokenize_text(line)) >= 3 and not line.endswith(":"):
            page = best_page_for_sentence(line, retrieved_chunks)
            if page:
                line = f"{line} [Page {page}]"
        updated.append(line)
    return "\n".join(updated).strip()


def validate_citations(answer, retrieved_chunks):
    valid_pages = {str(source["page"]) for source in retrieved_chunks}
    citations = re.findall(r"\[Page\s+(\d+)\]", answer, flags=re.IGNORECASE)
    invalid_pages = [page for page in citations if page not in valid_pages]
    return {
        "valid_pages": sorted(valid_pages, key=lambda value: int(value)),
        "citations": citations,
        "invalid_pages": invalid_pages,
        "has_citation": bool(citations),
    }

# ============================================================
# 11. OPTIONAL SOURCE-GROUNDED VERIFICATION
# ============================================================

def extract_answer_claims(answer):
    clean_answer = re.sub(r"\[Page\s+\d+\]", "", answer, flags=re.IGNORECASE)
    claims = []
    for line in clean_answer.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line.strip())
        if not line or (line.endswith(":") and len(line.split()) <= 8):
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            sentence = sentence.strip()
            if len(tokenize_text(sentence)) >= 3:
                claims.append(sentence)
    return claims[:10]


def verify_answer_with_sources(answer, retrieved_chunks):
    claims = extract_answer_claims(answer)
    if not claims:
        return {"results": [], "status": "No factual claims found."}
    if not retrieved_chunks:
        return {
            "results": [{"claim": claim, "label": "UNCERTAIN", "reason": "No retrieved source available."} for claim in claims],
            "status": "Verification unavailable.",
        }

    context = "\n\n".join(
        f"[Page {source['page']}]\n{source['text']}" for source in retrieved_chunks
    )
    claim_text = "\n".join(f"{i}. {claim}" for i, claim in enumerate(claims, 1))
    prompt = f"""Verify each claim using ONLY the supplied PDF sources.

PDF SOURCES:
{context}

CLAIMS:
{claim_text}

For each claim choose:
SUPPORTED = clearly supported by the PDF.
CONTRADICTED = the PDF clearly says the opposite.
NOT FOUND = the PDF does not provide evidence for the claim.
UNCERTAIN = evidence is ambiguous.

Be conservative. Check every claim independently. Return exactly one line per claim:
1 | SUPPORTED | Short reason
2 | CONTRADICTED | Short reason
3 | NOT FOUND | Short reason
4 | UNCERTAIN | Short reason
Do not add other text."""
    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": "You are a careful PDF evidence verifier. Use only supplied evidence."},
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            max_tokens=180,
        )
        raw = (response.choices[0].message.content or "").strip()
        results = {}
        for line in raw.splitlines():
            match = re.match(
                r"\s*(\d+)\s*\|\s*(SUPPORTED|CONTRADICTED|NOT FOUND|UNCERTAIN)\s*\|\s*(.*)",
                line,
                flags=re.IGNORECASE,
            )
            if match:
                number = int(match.group(1))
                if 1 <= number <= len(claims):
                    results[number] = {
                        "claim": claims[number - 1],
                        "label": match.group(2).upper(),
                        "reason": match.group(3).strip(),
                    }
        final_results = [
            results.get(i, {
                "claim": claim, "label": "UNCERTAIN",
                "reason": "Verifier did not return a valid result.",
            })
            for i, claim in enumerate(claims, 1)
        ]
        return {"results": final_results, "status": "Verification completed (heuristic)."}
    except Exception as error:
        return {
            "results": [{"claim": claim, "label": "UNCERTAIN", "reason": f"Verification error: {error}"} for claim in claims],
            "status": "Verification failed.",
        }

# ============================================================
# 12. CONVERSATIONAL QUERY REWRITING
# ============================================================

def is_contextual_question(question):
    question = question.lower()
    contextual_words = [
        "it", "its", "they", "them", "their", "this", "that", "these", "those",
        "another", "former", "latter", "above", "previous", "same",
    ]
    if any(re.search(rf"\b{word}\b", question) for word in contextual_words):
        return True
    if get_ordinal_number(question) is not None and any(
        re.search(rf"\b{word}\b", question)
        for word in ["difference", "point", "reason", "step", "method", "feature", "layer", "example", "application", "advantage", "disadvantage", "type", "one"]
    ):
        return True
    return any(phrase in question for phrase in [
        "give an example", "with example", "explain more", "explain further",
        "in simple words", "why", "how so",
    ])


def get_recent_conversation(chat_history):
    return "\n\n".join(
        f"{message['role'].upper()}: {message['content'].strip()}"
        for message in chat_history[-4:]
    )


def build_context_fallback(question, chat_history):
    previous_question, previous_answer = None, None
    for message in reversed(chat_history):
        if message["role"] == "assistant" and previous_answer is None:
            previous_answer = message["content"]
        elif message["role"] == "user" and previous_question is None:
            previous_question = message["content"]
        if previous_question and previous_answer:
            break
    if not previous_question:
        return question
    return (
        f"Previous topic: {previous_question}\n"
        f"Previous answer context: {previous_answer[:1000]}\n"
        f"Current question: {question}"
    )


def rewrite_question(question, chat_history):
    if not chat_history or not is_contextual_question(question):
        return question
    conversation = get_recent_conversation(chat_history)
    prompt = f"""Rewrite the latest question as a clear, standalone PDF search query.

Rules:
- Use previous user questions AND assistant answers to resolve references.
- Resolve words such as it, this, that, second difference and previous concept.
- Preserve the original meaning and topic.
- Do not answer the question.
- Return only one standalone search query.

CONVERSATION:
{conversation}

LATEST QUESTION:
{question}

STANDALONE SEARCH QUERY:"""
    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": "Rewrite follow-up questions for PDF retrieval. Return only the rewritten query."},
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            max_tokens=100,
        )
        rewritten = (response.choices[0].message.content or "").strip()
        rewritten = re.sub(r"^(standalone search query|rewritten query)\s*:\s*", "", rewritten, flags=re.IGNORECASE)
        rewritten = rewritten.strip("\"'` ")
        if not rewritten or rewritten.lower() == question.lower():
            return build_context_fallback(question, chat_history)
        return rewritten
    except Exception:
        return build_context_fallback(question, chat_history)

# ============================================================
# 13. SESSION STATE
# ============================================================

for key, default in {
    "active_pdf": None,
    "chat_history": [],
    "last_retrieved_sources": [],
    "last_application_list": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ============================================================
# 14. MAIN PDF WORKFLOW
# ============================================================

uploaded_file = st.file_uploader("Upload your PDF", type=["pdf"])

if uploaded_file:
    pdf_bytes = uploaded_file.getvalue()
    pdf_id = hashlib.sha256(pdf_bytes).hexdigest()

    if st.session_state.active_pdf != pdf_id:
        st.session_state.chat_history = []
        st.session_state.last_retrieved_sources = []
        st.session_state.last_application_list = None
        st.session_state.active_pdf = pdf_id

    st.success("PDF uploaded successfully!")

    page_contents, image_records = extract_pdf_content(pdf_bytes)
    page_chunks = cached_create_chunks(page_contents)
    chunks = [item["text"] for item in page_chunks]

    st.subheader("PDF Information")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Pages", len(page_contents))
    col2.metric("Images Extracted", len(image_records))
    col3.metric("Total Chunks", len(chunks))
    st.write(f"Images with OCR Text: {sum(1 for item in image_records if item[2])}")

    with st.expander("View PDF Images and OCR"):
        for caption, image_bytes, ocr_text in image_records:
            st.write(f"**{caption}**")
            if image_bytes:
                st.image(image_bytes)
            st.write(ocr_text or "No OCR text found.")

    if not chunks:
        st.error("No readable text found in this PDF.")
        st.stop()

    st.subheader("Hybrid Search Database")
    chunks_tuple = tuple(chunks)
    faiss_index, bm25_index = cached_build_databases(pdf_id, chunks_tuple)
    st.success("FAISS and BM25 databases ready!")
    st.write(f"Total Vectors Stored: {faiss_index.ntotal}")
    st.write(f"Total BM25 Documents: {len(chunks)}")
    st.write(f"Embedding Model: all-MiniLM-L6-v2")
    st.write("Embedding Dimensions: 384")
    st.write("Retrieval Method: FAISS cosine similarity + BM25 + RRF")
    st.write("Candidate Retrieval: Top 20")
    st.write("Final Retrieved Chunks: Top 5")
    st.caption(f"Groq LLM: {LLM_MODEL} | Streaming enabled")

    application_lists = extract_application_lists(page_chunks)

    # ========================================================
    # 15. CHAT INTERFACE
    # ========================================================

    st.subheader("💬 Chat with Your PDF")
    if st.button("Clear Chat"):
        st.session_state.chat_history = []
        st.session_state.last_retrieved_sources = []
        st.session_state.last_application_list = None
        st.rerun()

    verify_enabled = st.checkbox(
        "Run source-grounded answer verification (uses extra RAM)", value=False
    )
    st.caption(
      st.caption(
    "Normally keep this unchecked. Enable it when you want the Groq model "
    "to check answer claims against retrieved PDF text. Verification is heuristic."
)

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    with st.form("question_form", clear_on_submit=True):
        user_question = st.text_input("Ask a question about your PDF:")
        submitted = st.form_submit_button("Ask AI")

    # ========================================================
    # 16. QUESTION PROCESSING
    # ========================================================

    if submitted and user_question.strip():
        previous_history = list(st.session_state.chat_history)
        st.session_state.chat_history.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.write(user_question)

        try:
            answer = None
            retrieved_chunks = []
            answer_was_streamed = False

            # Direct extraction for the known PDF application-list structure.
            if is_applications_question(user_question) and application_lists:
                selected_list = application_lists[0]
                st.session_state.last_application_list = selected_list
                answer = (
                    "The PDF gives these specific applications of CNNs:\n\n"
                    + "\n".join(f"{i + 1}. {item}" for i, item in enumerate(selected_list["items"]))
                    + f"\n\n[Page {selected_list['page']}]"
                )
                source_index = selected_list["chunk_index"]
                retrieved_chunks = [{
                    "chunk_index": source_index,
                    "text": page_chunks[source_index]["text"],
                    "page": selected_list["page"],
                    "rrf_score": 1.0,
                    "semantic_rank": 1,
                    "keyword_rank": 1,
                }]

            # Follow-up asking for a numbered item from that extracted list.
            elif is_ordinal_application_question(user_question) and st.session_state.last_application_list:
                selected_list = st.session_state.last_application_list
                number = get_ordinal_number(user_question)
                items = selected_list["items"]
                if number <= len(items):
                    answer = (
                        f"The {number} application mentioned in the PDF is:\n\n"
                        f"{items[number - 1]} [Page {selected_list['page']}]"
                    )
                    source_index = selected_list["chunk_index"]
                    retrieved_chunks = [{
                        "chunk_index": source_index,
                        "text": page_chunks[source_index]["text"],
                        "page": selected_list["page"],
                        "rrf_score": 1.0,
                        "semantic_rank": 1,
                        "keyword_rank": 1,
                    }]
                else:
                    answer = "That numbered application is not available in the extracted PDF list."

            # Standard RAG flow.
            if answer is None:
                with st.spinner("Understanding your question..."):
                    search_query = rewrite_question(user_question, previous_history)
                with st.expander("View Rewritten Search Query"):
                    st.write(search_query)

                with st.spinner("Searching PDF..."):
                    retrieved_chunks = hybrid_search(
                        search_query, faiss_index, bm25_index, chunks, top_k=5
                    )
                for source in retrieved_chunks:
                    source["page"] = page_chunks[source["chunk_index"]]["page"]

                if not retrieved_chunks:
                    answer = "I could not find relevant information for this question in the PDF."
                elif is_who_invented_question(user_question) and not has_direct_invention_evidence(retrieved_chunks):
                    pages = sorted({source["page"] for source in retrieved_chunks})
                    page_text = ", ".join(f"[Page {page}]" for page in pages[:2])
                    answer = "The retrieved PDF sections do not identify who invented this. " + page_text
                else:
                    context = "\n\n".join(
                        f"[Source {i + 1} | Page {source['page']}]\n{source['text']}"
                        for i, source in enumerate(retrieved_chunks)
                    )
                    system_prompt = """You are a careful PDF question-answering assistant.

STRICT RULES:
1. Use ONLY facts explicitly stated in the supplied PDF context.
2. Do not use outside knowledge or fill gaps with assumptions.
3. Answer only what the user asked; do not add unrelated facts.
4. If the answer is absent, say: "The answer is not available in the provided PDF context."
5. Use simple English and normally answer in 2-4 sentences.
6. Every factual sentence must end with a citation like [Page 1].
7. Use only page numbers shown in the source headings.
8. If evidence is partial, clearly say it is partial.
9. Distinguish convolutional layers from pooling layers. Do not attribute convolution's feature extraction to pooling.
10. If pooling output shape ends with nc, the number of channels/depth is preserved; pooling reduces spatial height and width, not channel count.
11. Do not reverse the PDF's meaning. If unsure, say the PDF does not specify.
12. Prefer a short, directly supported answer over a broad explanation."""
                    user_prompt = (
                        f"Question:\n{user_question}\n\nRetrieved PDF context:\n{context}\n\n"
                        "Answer using only the supplied PDF context."
                    )
                    with st.chat_message("assistant"):
                        answer_placeholder = st.empty()
                        answer = ""
                        response_stream = client.chat.completions.create(
                            model=LLM_MODEL,
                            messages=[
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": user_prompt},
                            ],
                            temperature=0,
                            max_tokens=500,
                            stream=True,
                        )
                        for part in response_stream:
                            token = part.choices[0].delta.content or ""
                            if token:
                                answer += token
                                answer_placeholder.markdown(answer + " ▌")
                        answer = add_missing_citations(answer.strip(), retrieved_chunks)
                        answer_placeholder.markdown(answer)
                        answer_was_streamed = True

            # Add missing page references to deterministic answers too.
            if not answer_was_streamed and retrieved_chunks:
                answer = add_missing_citations(answer, retrieved_chunks)

            st.session_state.last_retrieved_sources = [
                {"page": source["page"], "text": source["text"]}
                for source in retrieved_chunks
            ]
            citation_check = validate_citations(answer, retrieved_chunks)

            if not answer_was_streamed:
                with st.chat_message("assistant"):
                    st.write(answer)
                    if citation_check["has_citation"] and not citation_check["invalid_pages"]:
                        st.success("Page citation found.")
                    else:
                        st.warning("No valid page citation could be matched to retrieved sources.")
            else:
                with st.chat_message("assistant"):
                    if citation_check["has_citation"] and not citation_check["invalid_pages"]:
                        st.success("Page citation found.")
                    else:
                        st.warning("No valid page citation could be matched to retrieved sources.")

            st.session_state.chat_history.append({"role": "assistant", "content": answer})

            # ====================================================
            # 17. OPTIONAL VERIFICATION UI
            # ====================================================
            if verify_enabled:
                with st.spinner("Verifying answer against PDF sources..."):
                    verification = verify_answer_with_sources(answer, retrieved_chunks)
                with st.expander("🔍 View Source-Grounded Verification", expanded=True):
                    st.caption(
                        "The Groq model compares claims with retrieved PDF evidence. "
                        "This is a heuristic, not proof of correctness."
                    )
                    st.write(verification["status"])
                    for index, item in enumerate(verification["results"], 1):
                        st.write(f"**Claim {index}:** {item['claim']}")
                        if item["label"] == "SUPPORTED":
                            st.success(f"SUPPORTED — {item['reason']}")
                        elif item["label"] == "CONTRADICTED":
                            st.error(f"CONTRADICTED — {item['reason']}")
                        elif item["label"] == "NOT FOUND":
                            st.warning(f"NOT FOUND — {item['reason']}")
                        else:
                            st.info(f"UNCERTAIN — {item['reason']}")

            # ====================================================
            # 18. RETRIEVED SOURCES + CITATION DIAGNOSTICS
            # ====================================================
            with st.expander("View Retrieved PDF Sources"):
                for index, source in enumerate(retrieved_chunks, 1):
                    st.write(f"### Source {index}")
                    st.write(f"PDF Page: {source['page']}")
                    st.write(source["text"])
                    st.write(f"RRF Score: {source.get('rrf_score', 'N/A')}")
                    st.write(f"Semantic Rank: {source.get('semantic_rank', 'N/A')}")
                    st.write(f"Keyword Rank: {source.get('keyword_rank', 'N/A')}")

            with st.expander("View Citation Validation"):
                st.write("Retrieved PDF pages:", citation_check["valid_pages"])
                st.write("Citations found:", citation_check["citations"])
                st.write("Invalid citations:", citation_check["invalid_pages"])
                st.write("Citation present:", citation_check["has_citation"])
                st.caption(
                    "This checks whether cited page numbers belong to retrieved sources. "
                    "It does not prove that the cited page supports the claim."
                )

            if st.session_state.last_application_list:
                with st.expander("View Extracted Application List"):
                    for index, item in enumerate(st.session_state.last_application_list["items"], 1):
                        st.write(f"{index}. {item}")
                    st.write("Source page:", st.session_state.last_application_list["page"])

        except Exception as error:
            st.error(f"Something went wrong: {error}")
            st.info(
                "Check your Groq API key, internet connection, and model availability. "
                "Make sure GROQ_API_KEY is configured in Streamlit Secrets."
            )

    # ========================================================
    # 19. VIEW ALL PDF TEXT CHUNKS
    # ========================================================
    with st.expander("View All PDF Text Chunks"):
        for index, item in enumerate(page_chunks, 1):
            with st.expander(f"Chunk {index} - Page {item['page']}"):
                st.write(item["text"])
