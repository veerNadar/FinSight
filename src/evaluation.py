import os
import sys
import json
import asyncio
sys.path.append("src")

from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.metrics.collections import Faithfulness, AnswerRelevancy

from agent import run_agent_query_with_contexts

from dotenv import load_dotenv
load_dotenv()

# RAGAS needs its own LLM as a "judge" - Groq's API is OpenAI-compatible.
judge_client = AsyncOpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)
judge_llm = llm_factory("openai/gpt-oss-120b", client=judge_client)
judge_embeddings = HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")

PAUSE_SECONDS = 20   # keeps us under Groq's tokens-per-minute limit
SCORE_ATTEMPTS = 3   # the judge model sometimes returns broken JSON; retrying usually works

test_cases = [
    "What was Infosys's operating margin in FY2024-25?",
    "How many employees does Infosys have?",
    "What was Infosys's revenue growth in FY2024-25?",
    "What did Infosys say about their AI strategy?",
    "What is Infosys's current stock price?",
    "What did Infosys say about revenue growth, and what's the sentiment?",
    "What was Infosys's return on equity in FY2024-25?",
    "What is the latest news about Infosys?",
]


async def score_with_retry(make_call):
    """Run one RAGAS metric call, retrying if the judge model returns invalid output."""
    last_error = None
    for attempt in range(SCORE_ATTEMPTS):
        try:
            return await make_call()
        except Exception as e:
            last_error = e
            print(f"   [retry {attempt + 1}/{SCORE_ATTEMPTS}] judge error: {type(e).__name__}")
            await asyncio.sleep(10)
    raise last_error


async def evaluate_case(question, faithfulness_metric, relevancy_metric):
    answer, contexts = run_agent_query_with_contexts(question)

    if not contexts:
        return {"question": question, "answer": answer, "faithfulness": None,
                "answer_relevancy": None, "note": "No tool contexts captured (agent failed or answered directly)"}

    try:
        faithfulness_result = await score_with_retry(lambda: faithfulness_metric.ascore(
            user_input=question, response=answer, retrieved_contexts=contexts))
        relevancy_result = await score_with_retry(lambda: relevancy_metric.ascore(
            user_input=question, response=answer))
    except Exception as e:
        return {"question": question, "answer": answer, "faithfulness": None,
                "answer_relevancy": None, "note": f"Judge error: {type(e).__name__}: {str(e)[:150]}"}

    return {"question": question, "answer": answer,
            "faithfulness": faithfulness_result.value,
            "answer_relevancy": relevancy_result.value, "note": None}


async def main():
    faithfulness_metric = Faithfulness(llm=judge_llm)
    relevancy_metric = AnswerRelevancy(llm=judge_llm, embeddings=judge_embeddings)

    results = []
    for i, question in enumerate(test_cases):
        result = await evaluate_case(question, faithfulness_metric, relevancy_metric)
        results.append(result)

        print(f"\n{'=' * 60}")
        print(f"Q{i + 1}: {result['question']}")
        print(f"Answer: {result['answer'][:200]}")
        if result["note"]:
            print(f"SKIPPED: {result['note']}")
        else:
            print(f"Faithfulness: {result['faithfulness']:.2f}   Answer relevancy: {result['answer_relevancy']:.2f}")

        if i < len(test_cases) - 1:
            await asyncio.sleep(PAUSE_SECONDS)

    faith = [r["faithfulness"] for r in results if r["faithfulness"] is not None]
    rel = [r["answer_relevancy"] for r in results if r["answer_relevancy"] is not None]

    print(f"\n\n{'=' * 60}")
    print(f"SUMMARY - {len(faith)} of {len(test_cases)} questions scored")
    if faith:
        print(f"Average Faithfulness:     {sum(faith) / len(faith):.2f}")
        print(f"Average Answer Relevancy: {sum(rel) / len(rel):.2f}")

    os.makedirs("tests", exist_ok=True)
    with open("tests/ragas_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("Saved details to tests/ragas_results.json")


if __name__ == "__main__":
    asyncio.run(main())