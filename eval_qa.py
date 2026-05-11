"""
Evaluation script for the real estate Q&A pipeline.
Runs 15 sample questions, judges each answer against ground truth via LLM, prints a scored table.

Usage: python eval_qa.py
"""
import asyncio
import json
import os

from dotenv import load_dotenv
from openai import AsyncOpenAI

from qa import answer_question
from shared.utils.constants import GPT4O_MINI

load_dotenv()

# ---------------------------------------------------------------------------
# Ground-truth questions and expected answers
# ---------------------------------------------------------------------------
QUESTIONS = [
    # (id, category, question, expected_answer)
    (
        "C1-Q1", "Fact Retrieval",
        "What is the property's total gross building area, year built, and current zoning?",
        "GBA: 5,431 SF. Year Built: 1900. Zoning: R6 / LH-1 (Limited Height District).",
    ),
    (
        "C1-Q2", "Fact Retrieval",
        "When does the Amazon lease expire, and what is the base rent for the first five years?",
        "Expiration: May 31, 2039. Base Rent Years 1-5: $434,480/year ($80.00/SF).",
    ),
    (
        "C1-Q3", "Fact Retrieval",
        "What is the required security deposit for the DHL lease, and in what form must it be paid?",
        "Amount: $100,000. Form: not explicitly a Letter of Credit; payments via ACH transfer.",
    ),
    (
        "C1-Q4", "Fact Retrieval",
        "What specific early access rights does FedEx have, and what is the purpose of this access?",
        (
            "60-day rent-free early possession starting April 1, 2026 (60 days before June 1, 2026 "
            "commencement) to conduct fit-out including proprietary automated sorting system installation."
        ),
    ),
    (
        "C1-Q5", "Fact Retrieval",
        "What are the projected annual real estate taxes for the property post-renovation?",
        "$45,000 per year (representing an estimated 65% increase from current $27,261).",
    ),
    (
        "C2-Q1", "Cross-Document",
        "Which of the three potential tenants (Amazon, DHL, or FedEx) offers the highest starting annual base rent?",
        "Amazon: $434,480. FedEx: $290,000. DHL: $275,000. Result: Amazon offers the highest.",
    ),
    (
        "C2-Q2", "Cross-Document",
        "Does the As-Is tax liability mentioned in the leases match the current tax liability reported in the Offering Memorandum?",
        "Yes. Both the Amazon and DHL leases and the OM cite $27,261 for the 2013/2014 tax period.",
    ),
    (
        "C2-Q3", "Cross-Document",
        "How do the maintenance responsibilities for the building's roof differ between the Amazon and FedEx leases?",
        (
            "Amazon: tenant responsible for repair/replacement as part of initial build-out. "
            "FedEx: must replace existing membrane with FM Global-rated TPO system within first 24 months."
        ),
    ),
    (
        "C2-Q4", "Cross-Document",
        "Is the Permitted Use for DHL consistent with the last-mile logistics operations described in the FedEx lease?",
        "Yes. DHL: 'last-mile logistics and distribution'. FedEx: 'automated sorting facility and last-mile logistics'.",
    ),
    (
        "C2-Q5", "Cross-Document",
        "Does the gross building area in the FedEx lease align with the square footage used for Stabilized Revenue projections in the Operating Statement?",
        "Yes. Both documents use 5,431 SF as the total gross building area.",
    ),
    (
        "C3-Q1", "Analytical",
        "Which tenant lease presents the most significant rent step-up (percentage increase) between years 5 and 6?",
        (
            "Amazon: ~18.7% ($80/SF to $95/SF). DHL: 15.0% ($275,000 to $316,250). "
            "FedEx: 15.0% ($290,000 to $333,500). Result: Amazon has the highest increase."
        ),
    ),
    (
        "C3-Q2", "Analytical",
        "If the property is converted to residential use as proposed in the OM, how does the break-even rent compare to the Year 1 rent offered by Amazon?",
        "Break-even: $32/SF. Amazon Year 1: $80/SF. Amazon's commercial rent is 2.5x the residential break-even.",
    ),
    (
        "C3-Q3", "Analytical",
        "What is the primary Landmarks/Historic District risk identified across the documents, and how do the leases mitigate this for the Landlord?",
        (
            "Risk: building is 113+ years old in Cobble Hill Historic District; exterior changes require "
            "NYC LPC approval. Mitigation: leases require tenants to accept 'As-Is' and assume all LPC approval costs."
        ),
    ),
    (
        "C3-Q4", "Analytical",
        "Based on the Security Deposit requirements, which tenant is perceived to have the lowest credit risk?",
        (
            "FedEx ($150,000 LOC) and Amazon ($217,240 LOC) both use Letters of Credit from major institutions, "
            "indicating higher creditworthiness than DHL's $100,000 cash deposit."
        ),
    ),
    (
        "C3-Q5", "Analytical",
        "Given the building's age and shell condition, which lease places the greatest financial burden for structural remediation on the tenant?",
        "FedEx: 'Absolute Net' lease explicitly requires tenant to assume all structural maintenance including masonry walls and foundation stabilization.",
    ),
]

# ---------------------------------------------------------------------------
# LLM judge prompt
# ---------------------------------------------------------------------------
JUDGE_PROMPT = """You are evaluating a real estate Q&A pipeline.
For each question, compare the pipeline's answer to the expected answer.

Scoring:
- PASS (1.0): All key facts correct and present
- PARTIAL (0.5): Main conclusion correct but missing specific figures or details
- FAIL (0.0): Wrong conclusion or key facts missing/wrong

Return ONLY a JSON array, one object per question:
[{{"qid": "...", "verdict": "PASS|PARTIAL|FAIL", "score": 1.0, "note": "one sentence"}}]

Questions to evaluate:
{questions_json}
"""


async def run_eval():
    neo4j_uri = os.getenv("NEO4J_URI")
    neo4j_username = os.getenv("NEO4J_USERNAME")
    neo4j_password = os.getenv("NEO4J_PASSWORD")
    openai_api_key = os.getenv("OPENAI_API_KEY")

    if not all([neo4j_uri, neo4j_username, neo4j_password, openai_api_key]):
        print("Error: Missing required environment variables. Check your .env file.")
        return

    client = AsyncOpenAI(api_key=openai_api_key)

    print("=" * 60)
    print("EVAL — 74 Amity Street Q&A Pipeline")
    print(f"Model: {GPT4O_MINI}   Questions: {len(QUESTIONS)}")
    print("=" * 60)

    # ------------------------------------------------------------------
    # Step 1: Run each question through the pipeline sequentially
    # ------------------------------------------------------------------
    results = []
    for qid, category, question, expected in QUESTIONS:
        print(f"\n[{qid}] Querying: {question[:80]}...")
        pipeline_answer = await answer_question(
            question, client, neo4j_uri, neo4j_username, neo4j_password, history=[]
        )
        print(f"[{qid}] → done ({len(pipeline_answer)} chars)")
        results.append(
            {
                "qid": qid,
                "category": category,
                "question": question,
                "expected": expected,
                "pipeline_answer": pipeline_answer,
            }
        )

    # ------------------------------------------------------------------
    # Step 2: Single batched LLM judge call
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Running LLM judge on all answers...")
    print("=" * 60)

    judge_input = [
        {
            "qid": r["qid"],
            "question": r["question"],
            "expected": r["expected"],
            "pipeline_answer": r["pipeline_answer"],
        }
        for r in results
    ]

    judge_response = await client.chat.completions.create(
        model=GPT4O_MINI,
        messages=[
            {
                "role": "user",
                "content": JUDGE_PROMPT.format(
                    questions_json=json.dumps(judge_input, indent=2)
                ),
            }
        ],
        max_tokens=2000,
        temperature=0,
        response_format={"type": "json_object"},
    )

    raw_judge = judge_response.choices[0].message.content
    # The model wraps the array in an object when using json_object format
    parsed = json.loads(raw_judge)
    # Handle both {"results": [...]} and a bare array wrapped in any key
    if isinstance(parsed, list):
        verdicts = parsed
    else:
        # Find the first list value in the object
        verdicts = next(v for v in parsed.values() if isinstance(v, list))

    # Index verdicts by qid for easy lookup
    verdict_by_qid = {v["qid"]: v for v in verdicts}

    # Merge verdicts back into results
    for r in results:
        v = verdict_by_qid.get(r["qid"], {})
        r["verdict"] = v.get("verdict", "FAIL")
        r["score"] = float(v.get("score", 0.0))
        r["note"] = v.get("note", "")

    # ------------------------------------------------------------------
    # Step 3: Print final table
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS — 74 Amity Street")
    print("=" * 60)
    header = f" {'ID':<8} {'Category':<16} {'Verdict':<8} {'Score':<6}  Note"
    print(header)
    print("-" * 60)

    total_score = 0.0
    pass_count = partial_count = fail_count = 0
    for r in results:
        verdict = r["verdict"]
        score = r["score"]
        note = r["note"]
        total_score += score
        if verdict == "PASS":
            pass_count += 1
        elif verdict == "PARTIAL":
            partial_count += 1
        else:
            fail_count += 1

        print(
            f" {r['qid']:<8} {r['category']:<16} {verdict:<8} {score:<6.1f}  {note[:55]}"
        )

    max_score = len(QUESTIONS) * 1.0
    pct = int(round(total_score / max_score * 100))
    print("-" * 60)
    print(f" Total: {total_score:.1f} / {max_score:.1f}  ({pct}%)")
    print(f" PASS: {pass_count}  PARTIAL: {partial_count}  FAIL: {fail_count}")
    print("=" * 60)

    # ------------------------------------------------------------------
    # Step 4: Save full results to JSON
    # ------------------------------------------------------------------
    output_path = os.path.join(os.path.dirname(__file__), "eval_results.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nFull results saved to: {output_path}")


if __name__ == "__main__":
    asyncio.run(run_eval())
