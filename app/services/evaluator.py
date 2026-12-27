import sys
from app.services.rag_service import generate_support_answer

EVAL_DATASET = [
    {
        "query": "What is the non-maintenance charge for FinBase Prime and FinBase Plus?",
        "expected_doc_id": "FB-SAV-2026",
        "expected_keywords": ["250", "500", "18%"],
        "should_be_grounded": True,
    },
    {
        "query": "What is the foreclosure charge on a FinBase personal loan after 12 EMIs?",
        "expected_doc_id": "FB-LOAN-2026",
        "expected_keywords": ["zero", "12"],
        "should_be_grounded": True,
    },
    {
        "query": "How many reward points do I earn per 150 spent online on FinBase Platinum Credit Card?",
        "expected_doc_id": "FB-CC-2026",
        "expected_keywords": ["4", "150"],
        "should_be_grounded": True,
    },
    {
        "query": "What is the daily transaction limit for UPI and IMPS?",
        "expected_doc_id": "FB-PAY-2026",
        "expected_keywords": ["1,00,000", "5,00,000"],
        "should_be_grounded": True,
    },
    {
        "query": "What are the Video-KYC operating hours?",
        "expected_doc_id": "FB-KYC-2026",
        "expected_keywords": ["8:00", "10:00"],
        "should_be_grounded": True,
    },
    {
        "query": "Does FinBase offer gold loans or stock broking?",
        "expected_doc_id": None,
        "expected_keywords": [],
        "should_be_grounded": False,
    },
]

def run_evaluation():
    sys.stdout.reconfigure(encoding="utf-8")
    total = len(EVAL_DATASET)
    citation_hits = 0
    keyword_hits = 0
    guardrail_hits = 0

    for idx, case in enumerate(EVAL_DATASET, start=1):
        res = generate_support_answer(case["query"])
        answer_lower = res["answer"].lower()
        cited_docs = [c["doc_id"] for c in res["citations"]]

        # 1. Grounding / Guardrail check
        guardrail_ok = res["grounded"] == case["should_be_grounded"]
        if guardrail_ok:
            guardrail_hits += 1

        # 2. Citation accuracy check
        if case["should_be_grounded"]:
            cit_ok = case["expected_doc_id"] in cited_docs
            kw_ok = all(kw.lower() in answer_lower for kw in case["expected_keywords"])
        else:
            cit_ok = len(cited_docs) == 0
            kw_ok = True

        if cit_ok:
            citation_hits += 1
        if kw_ok:
            keyword_hits += 1

        print(f"[{idx}/{total}] Query: {case['query']}")
        print(f"       Grounded OK: {guardrail_ok} | Citation OK: {cit_ok} | Facts OK: {kw_ok}")

    print("\n" + "=" * 50)
    print(f"Guardrail & Hallucination Control : {guardrail_hits}/{total} ({guardrail_hits/total:.0%})")
    print(f"Citation Precision                : {citation_hits}/{total} ({citation_hits/total:.0%})")
    print(f"Factual Keyword Accuracy          : {keyword_hits}/{total} ({keyword_hits/total:.0%})")
    print("=" * 50)

if __name__ == "__main__":
    run_evaluation()
