# rag.py

import json
import re
from pathlib import Path

import numpy as np
import ollama

from pypdf import PdfReader
from rdflib import Graph, Namespace, RDF, RDFS


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"
ONTOLOGY_PATH = BASE_DIR / "ontology.ttl"
CHUNKS_PATH = BASE_DIR / "chunks.json"

LLM = "gemma3:12b"
EMBED = "nomic-embed-text"

MIN_SCORE = 0.55
ONTOLOGY_BONUS = 0.1
TOP_K = 4

C = Namespace("http://example.org/counsel#")

# Load the ontology
onto = Graph()
onto.parse(str(ONTOLOGY_PATH), format="turtle")


# --------------------------------------------------
# Read knowledge documents
# --------------------------------------------------

def read(path):
    """Read text from a PDF or a text file."""

    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))

        return " ".join(
            page.extract_text() or ""
            for page in reader.pages
        )

    return path.read_text(encoding="utf-8")


# --------------------------------------------------
# Generate embeddings
# --------------------------------------------------

def embed(texts):
    """Generate normalised embeddings using Ollama."""

    response = ollama.embed(
        model=EMBED,
        input=texts
    )

    vectors = np.array(
        response["embeddings"],
        dtype=np.float32
    )

    norms = np.linalg.norm(
        vectors,
        axis=1,
        keepdims=True
    )

    # Avoid division by zero
    norms = np.maximum(norms, 1e-12)

    return vectors / norms


# --------------------------------------------------
# Build document index
# --------------------------------------------------

def build_index(size=180, overlap=40):
    """
    Read documents, divide them into overlapping chunks,
    and generate embeddings for semantic retrieval.
    """

    chunks = []

    if not DOCS_DIR.exists():
        raise FileNotFoundError(
            f"Knowledge documents folder not found: {DOCS_DIR}"
        )

    for file_path in sorted(DOCS_DIR.glob("*")):

        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in [".txt", ".pdf"]:
            continue

        document_text = read(file_path)
        words = document_text.split()

        step = size - overlap

        for i in range(0, len(words), step):

            chunk_text = " ".join(
                words[i:i + size]
            )

            if chunk_text.strip():

                chunks.append({
                    "source": file_path.name,
                    "text": chunk_text
                })

    if not chunks:
        raise ValueError(
            "No readable knowledge documents were found in the docs folder."
        )

    # Save chunks for inspection
    CHUNKS_PATH.write_text(
        json.dumps(chunks, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    # Generate document embeddings
    vectors = embed([
        "search_document: " + chunk["text"]
        for chunk in chunks
    ])

    return chunks, vectors


# --------------------------------------------------
# Detect concerns using ontology keywords
# --------------------------------------------------

def find_concerns(query):
    """
    Match user query keywords against the keywords
    defined in the ontology.
    """

    found = []

    q = query.lower().replace("’", "'")

    for subject, _, keyword in onto.triples(
        (None, C.keyword, None)
    ):

        keyword_text = str(keyword).lower()

        pattern = (
            r"\b" +
            re.escape(keyword_text) +
            r"\b"
        )

        if re.search(pattern, q) and subject not in found:
            found.append(subject)

    return found


# --------------------------------------------------
# Retrieve ontology-linked resources
# --------------------------------------------------

def linked(concerns, relation):
    """Return resources connected to detected concerns."""

    return [
        obj
        for concern in concerns
        for obj in onto.objects(concern, relation)
    ]


# --------------------------------------------------
# Create ontology debug information
# --------------------------------------------------

def create_debug_info(
    concerns,
    labels,
    linked_documents,
    wanted,
    ranking_details
):
    """Prepare information for the Streamlit debug panel."""

    return {
        "detected_concerns": [
            str(concern).split("#")[-1]
            for concern in concerns
        ],

        "concern_labels": labels,

        "linked_resources": [
            {
                "resource": str(document).split("#")[-1],
                "title": str(
                    onto.value(document, C.title) or ""
                ),
                "source": str(
                    onto.value(document, C.source) or ""
                )
            }
            for document in linked_documents
        ],

        "preferred_source_files": sorted(wanted),

        "minimum_similarity_threshold": MIN_SCORE,

        "ontology_bonus": ONTOLOGY_BONUS,

        "ranking_details": ranking_details
    }


# --------------------------------------------------
# Generate chatbot answer
# --------------------------------------------------

def answer(query, index, use_ontology=True):

    # ----------------------------------------------
    # 1. Detect concerns
    # ----------------------------------------------

    detected_concerns = find_concerns(query)

    # ----------------------------------------------
    # 2. Crisis referral check
    # This check always runs, even if ontology-based
    # retrieval is disabled.
    # ----------------------------------------------

    referrals = linked(
        detected_concerns,
        C.requiresReferral
    )

    if referrals:

        referral_lines = "\n".join(
            f"- {onto.value(referral, C.title)}"
            for referral in referrals
        )

        crisis_debug = {
            "detected_concerns": [
                str(concern).split("#")[-1]
                for concern in detected_concerns
            ],

            "referral_resources": [
                {
                    "resource": str(referral).split("#")[-1],
                    "title": str(
                        onto.value(referral, C.title) or ""
                    ),
                    "source": str(
                        onto.value(referral, C.source) or ""
                    )
                }
                for referral in referrals
            ]
        }

        return {
            "text": (
                "I'm really sorry you're going through this. "
                "Your safety matters, and you deserve support "
                "from a person now. Please contact:\n"
                + referral_lines
                + "\n\nIf you are in immediate danger, go to "
                "the nearest hospital and ask someone you "
                "trust to stay with you."
            ),

            "concerns": ["crisis risk"],

            "evidence": [],

            "ontology_debug": crisis_debug
        }

    # ----------------------------------------------
    # 3. Enable or disable ontology-based retrieval
    # ----------------------------------------------

    concerns = (
        detected_concerns
        if use_ontology
        else []
    )

    # ----------------------------------------------
    # 4. Check vague queries
    # ----------------------------------------------

    vague = re.search(
        r"\b(help|problem|struggling|not okay|worried|confused)\b",
        query.lower()
    )

    if not concerns and (
        len(query.split()) < 4
        or (vague and len(query.split()) < 12)
    ):

        return {
            "text": (
                "Could you tell me a bit more? "
                "Is it about studies, exams, settling in, "
                "or something else?"
            ),

            "concerns": [],

            "evidence": [],

            "ontology_debug": {
                "detected_concerns": [],
                "concern_labels": [],
                "linked_resources": [],
                "preferred_source_files": [],
                "ranking_details": []
            }
        }

    # ----------------------------------------------
    # 5. Get document chunks and embeddings
    # ----------------------------------------------

    chunks, vectors = index

    # ----------------------------------------------
    # 6. Get ontology concern labels
    # ----------------------------------------------

    labels = [
        str(onto.value(concern, RDFS.label))
        for concern in concerns
    ]

    # ----------------------------------------------
    # 7. Find recommended ontology documents
    # ----------------------------------------------

    linked_documents = linked(
        concerns,
        C.recommendsResource
    )

    wanted = {
        str(onto.value(document, C.source))
        for document in linked_documents
        if onto.value(document, C.source)
    }

    # ----------------------------------------------
    # 8. Generate query embedding
    # ----------------------------------------------

    query_text = " ".join(
        [query] + labels
    )

    query_vector = embed([
        "search_query: " + query_text
    ])[0]

    # Calculate original cosine similarity.
    # The vectors and query vector are normalised.
    scores = vectors @ query_vector

    # ----------------------------------------------
    # 9. Calculate ontology-adjusted ranking
    # ----------------------------------------------

    ranking_details = []

    for i in range(len(chunks)):

        base_score = float(scores[i])

        # Add 0.1 if the chunk belongs to a
        # source file recommended by the ontology.
        bonus = (
            ONTOLOGY_BONUS
            if chunks[i]["source"] in wanted
            else 0.0
        )

        adjusted_score = base_score + bonus

        ranking_details.append({
            "chunk_number": i + 1,

            "source": chunks[i]["source"],

            "cosine_similarity": round(
                base_score, 3
            ),

            "ontology_bonus": round(
                bonus, 3
            ),

            "ranking_score": round(
                adjusted_score, 3
            ),

            "passes_min_score": (
                base_score >= MIN_SCORE
            )
        })

    # ----------------------------------------------
    # 10. Sort chunks using adjusted ranking score
    # ----------------------------------------------

    # Only chunks whose ORIGINAL cosine similarity reaches MIN_SCORE
    # are eligible; the ontology bonus then affects their order only.
    ranked = sorted(
        [i for i in range(len(chunks)) if scores[i] >= MIN_SCORE],
        key=lambda i: (
            scores[i]
            + (
                ONTOLOGY_BONUS
                if chunks[i]["source"] in wanted
                else 0.0
            )
        ),
        reverse=True
    )[:TOP_K]

    # Debug information follows the same top-four order
    top_ranking_details = [
        ranking_details[i]
        for i in ranked
    ]

    # ----------------------------------------------
    # 11. Apply original cosine similarity threshold
    # ----------------------------------------------

    evidence = []

    for i in ranked:

        # Important:
        # Filtering uses original cosine similarity,
        # not the ontology-adjusted ranking score.
        if scores[i] >= MIN_SCORE:

            evidence.append({
                "source": chunks[i]["source"],

                "text": chunks[i]["text"],

                "score": round(
                    float(scores[i]), 3
                )
            })

    # ----------------------------------------------
    # 12. Prepare ontology debug information
    # ----------------------------------------------

    ontology_debug = create_debug_info(
        concerns=concerns,
        labels=labels,
        linked_documents=linked_documents,
        wanted=wanted,
        ranking_details=top_ranking_details
    )

    # ----------------------------------------------
    # 13. Abstain if no evidence passes threshold
    # ----------------------------------------------

    if not evidence:

        return {
            "text": (
                "I couldn't find reliable information "
                "about that in my documents. Please ask "
                "your university's student support office."
            ),

            "concerns": labels,

            "evidence": [],

            "ontology_debug": ontology_debug
        }

    # ----------------------------------------------
    # 14. Identify source types
    # ----------------------------------------------

    for item in evidence:

        item["type"] = (
            "University information"
            if item["source"].startswith("uni_")
            else "General guidance"
        )

    # ----------------------------------------------
    # 15. Construct context for the LLM
    # ----------------------------------------------

    context = "\n\n".join(
        (
            f"[{item['source']} | {item['type']}] "
            f"{item['text']}"
        )
        for item in evidence
    )

    system_prompt = (
        "You are a student support assistant, not a "
        "counsellor or doctor. Never diagnose. "
        "Answer only from the CONTEXT and cite file names "
        "in brackets. If the context does not answer the "
        "question, say so. Never invent policies or contacts. "
        "Use two headings, 'University information' and "
        "'General guidance', based on the label of each source. "
        "Leave out a heading that has no source."
    )

    # ----------------------------------------------
    # 16. Generate response using Ollama
    # ----------------------------------------------

    reply = ollama.chat(
        model=LLM,

        options={
            "temperature": 0.2
        },

        messages=[
            {
                "role": "system",
                "content": system_prompt
            },

            {
                "role": "user",
                "content": (
                    f"CONCERNS: {labels}\n"
                    f"CONTEXT:\n{context}\n\n"
                    f"QUESTION: {query}"
                )
            }
        ]
    )

    response_text = reply["message"]["content"]

    # ----------------------------------------------
    # 17. Add wellbeing referral rule
    # ----------------------------------------------

    is_wellbeing_concern = any(
        (concern, RDF.type, C.WellbeingConcern) in onto
        for concern in concerns
    )

    if is_wellbeing_concern:

        response_text += (
            "\n\n**Referral:** if this continues or "
            "affects your studies, please arrange a "
            "consultation with a KDU counsellor."
        )

    # ----------------------------------------------
    # 18. Return final result
    # ----------------------------------------------

    return {
        "text": response_text,

        "concerns": labels,

        "evidence": evidence,

        "ontology_debug": ontology_debug
    }