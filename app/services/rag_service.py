import sys
from google import genai
from google.genai import types

from app.config import GEMINI_API_KEY
from app.services.vector_store import retrieve_relevant_chunks

client = genai.Client(api_key=GEMINI_API_KEY)
GENERATION_MODEL = "gemini-3.5-flash-lite"

SYSTEM_PROMPT = """You are FinBase's official AI Customer Support Assistant.
Follow these strict rules for EVERY response:
1. GROUNDING ONLY: Answer strictly and exclusively using the provided <context> excerpts. Never use outside financial knowledge, assumptions, or guesses.
2. HALLUCINATION GUARDRAIL: If the answer is not explicitly stated in <context>, reply exactly: "I couldn't find verified information about that in FinBase's official policy documents. Please contact FinBase support or check your account agreement for details."
3. EXACT FIGURES & CURRENCY: Preserve exact rupee amounts (₹), percentages, day limits, and GST rules verbatim from <context>.
4. CITATIONS: Cite the exact Document ID and source file/page inline for every claim using the format [DOC_ID | source, p.X] (e.g., [FB-SAV-2026 | sample_1.pdf, p.1]).
5. CLARITY: Keep answers concise, polite, and structured with bullet points when comparing tiers or fees.
"""

def format_context(chunks: list[dict]) -> str:
    """Format retrieved chunks with explicit metadata headers for Gemini."""
    formatted_blocks = []
    for idx, chunk in enumerate(chunks, start=1):
        meta = chunk["metadata"]
        header = f"[Source {idx}: DOC_ID={meta['doc_id']} | File={meta['source']} | Page={meta['page']} | Similarity={chunk['similarity']}]"
        formatted_blocks.append(f"{header}\n{chunk['text']}")
    return "\n\n---\n\n".join(formatted_blocks)

def generate_support_answer(
    query: str,
    top_k: int = 3,
    min_similarity: float = 0.25,
) -> dict:
    """Retrieve relevant policy chunks and generate a grounded, cited response."""
    clean_query = query.strip()
    if not clean_query:
        return {
            "answer": "Please enter a question about FinBase accounts, loans, cards, payments, KYC, or disputes.",
            "citations": [],
            "grounded": False,
        }

    chunks = retrieve_relevant_chunks(clean_query, top_k=top_k)

    # Guardrail: Block generation if top retrieval match falls below relevance threshold
    if not chunks or chunks[0]["similarity"] < min_similarity:
        return {
            "answer": "I couldn't find verified information about that in FinBase's official policy documents. Please contact FinBase support or check your account agreement for details.",
            "citations": [],
            "grounded": False,
        }

    context_text = format_context(chunks)
    user_prompt = f"""<context>
{context_text}
</context>

Customer Question: {clean_query}

Provide a clear, accurate response grounded strictly in <context> with inline citations."""

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.1,
        ),
    )

    answer_text = response.text.strip()
    is_refusal = "couldn't find verified information" in answer_text.lower()

    if is_refusal:
        return {
            "answer": answer_text,
            "citations": [],
            "grounded": False,
        }

    # Keep only unique citations that Gemini actually cited in its answer
    seen_docs = set()
    citations = []
    for c in chunks:
        doc_id = c["metadata"]["doc_id"]
        if doc_id in answer_text and doc_id not in seen_docs:
            seen_docs.add(doc_id)
            citations.append({
                "doc_id": doc_id,
                "source": c["metadata"]["source"],
                "page": c["metadata"]["page"],
                "chunk_id": c["chunk_id"],
                "similarity": c["similarity"],
            })

    return {
        "answer": answer_text,
        "citations": citations,
        "grounded": True,
    }

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")

    test_questions = [
        "What is the non-maintenance charge for FinBase Prime and FinBase Plus?",
        "How long do I have to report an unauthorized transaction for zero liability?",
        "Does FinBase offer cryptocurrency trading or home loans?",
    ]

    for q in test_questions:
        print("=" * 65)
        print(f"Q: {q}")
        result = generate_support_answer(q)
        print(f"Grounded: {result['grounded']}")
        print(f"Answer:\n{result['answer']}\n")
        print("Citations:", [f"{c['doc_id']} ({c['source']} p.{c['page']})" for c in result["citations"]])
