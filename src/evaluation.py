import sys
import asyncio
sys.path.append("src")

from typing import List
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.metrics.collections import Faithfulness, AnswerRelevancy

from agent import run_agent_query_with_contexts

import os
from dotenv import load_dotenv
load_dotenv()

judge_client = AsyncOpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)
judge_llm = llm_factory("openai/gpt-oss-120b", client=judge_client)
judge_embeddings = HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")


test_cases = [
    {"question": "What was Infosys's operating margin in FY2024-25?"},
    {"question": "How many employees does Infosys have?"},
    {"question": "What was Infosys's revenue growth in FY2024-25?"},
    {"question": "What did Infosys say about their AI strategy?"},
    {"question": "What is Infosys's current stock price?"},
    {"question": "What did Infosys say about revenue growth, and what's the sentiment?"},
    {"question": "What was Infosys's return on equity in FY2024-25?"},
    {"question": "What is the latest news about Infosys?"},
]


async def evaluate_case(case, faithfulness_metric, relevancy_metric):
    answer, contexts = run_agent_query_with_contexts(case["question"])

    if not contexts:
        return {
            "question": case["question"],
            "answer": answer,
            "faithfulness": None,
            "answer_relevancy": None,
            "note": "No tool contexts captured (agent may have failed or answered directly)"
        }

    faithfulness_result = await faithfulness_metric.ascore(
        user_input=case["question"],
        response=answer,
        retrieved_contexts=contexts
    )

    relevancy_result = await relevancy_metric.ascore(
        user_input=case["question"],
        response=answer
    )

    return {
        "question": case["question"],
        "answer": answer,
        "faithfulness": faithfulness_result.value,
        "answer_relevancy": relevancy_result.value,
        "note": None
    }


async def main():
    faithfulness_metric = Faithfulness(llm=judge_llm)
    relevancy_metric = AnswerRelevancy(llm=judge_llm, embeddings=judge_embeddings)

    results = []
    for case in test_cases:
        result = await evaluate_case(case, faithfulness_metric, relevancy_metric)
        results.append(result)
        print(f"\n{'='*60}")
        print(f"Question: {result['question']}")
        print(f"Answer: {result['answer'][:150]}")
        if result["note"]:
            print(f"SKIPPED: {result['note']}")
        else:
            print(f"Faithfulness: {result['faithfulness']:.2f}")
            print(f"Answer relevancy: {result['answer_relevancy']:.2f}")

    valid_faithfulness = [r["faithfulness"] for r in results if r["faithfulness"] is not None]
    valid_relevancy = [r["answer_relevancy"] for r in results if r["answer_relevancy"] is not None]

    print(f"\n\n{'='*60}")
    print(f"SUMMARY ({len(valid_faithfulness)}/{len(test_cases)} questions scored)")
    if valid_faithfulness:
        print(f"Average Faithfulness: {sum(valid_faithfulness)/len(valid_faithfulness):.2f}")
        print(f"Average Answer Relevancy: {sum(valid_relevancy)/len(valid_relevancy):.2f}")


if __name__ == "__main__":
    asyncio.run(main())