import os
import re
import sys
sys.path.append("src")

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain.agents import create_agent
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type
from groq import RateLimitError, BadRequestError
from langgraph.errors import GraphRecursionError

from embeddings import load_embedding_model, get_chroma_collection, query_collection
from retrieval import get_cohere_client, rerank_results
from sentiment import load_finbert_model, analyze_sentiment
from tavily import TavilyClient

load_dotenv()

embed_model = load_embedding_model()
chroma_collection = get_chroma_collection()
cohere_client = get_cohere_client()
finbert_tokenizer, finbert_model = load_finbert_model()
tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

FACT_PREFIX = "KEY FACT:"
DEBUG = os.getenv("FINSIGHT_DEBUG") == "1"


# ---------- Tool-call budget, enforced in code (a prompt alone is only a request) ----------
MAX_TOOL_CALLS = 3
_call_log = {"count": 0, "seen": set()}


def _reset_call_log():
    _call_log["count"] = 0
    _call_log["seen"] = set()


def _guard(tool_name, text):
    """Return a stop message if this call is a repeat or the budget is used up; otherwise None."""
    key = (tool_name, " ".join(text.lower().split()))
    if key in _call_log["seen"]:
        return ("You already ran this exact call. Do not repeat it. Give your final answer now "
                "using what you have, or say you could not find it.")
    if _call_log["count"] >= MAX_TOOL_CALLS:
        return ("TOOL LIMIT REACHED. Do not call any more tools. Give your final answer now using "
                "only the information already retrieved; if it is not there, say you could not find it.")
    _call_log["seen"].add(key)
    _call_log["count"] += 1
    return None


@tool
def search_documents(query: str) -> str:
    """Search the Infosys FY2024-25 annual report for relevant information using semantic search
    and reranking. This document contains FY2024-25 figures and one prior-year (FY2023-24) comparison
    only - it does NOT contain data for years before FY2023-24. ALWAYS use this tool first for
    questions about Infosys's reported financials, employees, business segments, strategy, or
    operations."""
    stop = _guard("search_documents", query)
    if stop:
        return stop

    # 1) Always include the two closest curated fact cards as candidates.
    query_vec = embed_model.encode([query]).tolist()
    fact_hits = chroma_collection.query(
        query_embeddings=query_vec, n_results=2, where={"source": "curated_key_facts"}
    )
    fact_docs = fact_hits["documents"][0]

    # 2) Normal semantic search over the PDF chunks (skip cards - already included above).
    results = query_collection(query, chroma_collection, embed_model, n_results=10)
    pdf_docs = [d for d in results["documents"][0] if not d.startswith(FACT_PREFIX)]

    # 3) Rerank cards + PDF chunks together, keep the best 2, key facts first.
    candidates = fact_docs + pdf_docs
    reranked = rerank_results(query, candidates, cohere_client, top_n=2)
    chosen = [candidates[r.index] for r in reranked]
    chosen.sort(key=lambda d: 0 if d.startswith(FACT_PREFIX) else 1)

    output = ""
    for d in chosen:
        if d.startswith(FACT_PREFIX):
            output += f"\n[KEY FACT]\n{d[len(FACT_PREFIX):].strip()}\n"
        else:
            output += ("\n[REPORT EXCERPT - may be a flattened table with missing column headers]\n"
                       f"{d[:700]}\n")

    if DEBUG:
        for d in chosen:
            print("   [debug] returned:", d[:90].replace("\n", " "))

    return output


@tool
def analyze_text_sentiment(text: str) -> str:
    """Analyze the financial sentiment (positive/negative/neutral) of a given piece of text.
    Use this after retrieving text to understand the tone of financial statements or commentary."""
    stop = _guard("analyze_text_sentiment", text[:200])
    if stop:
        return stop

    label, scores = analyze_sentiment(text, finbert_tokenizer, finbert_model)
    return f"Sentiment: {label} (positive: {scores['positive']}, negative: {scores['negative']}, neutral: {scores['neutral']})"


@tool
def web_search(query: str) -> str:
    """Search the live web for current information not available in the annual report -
    such as recent news, current stock price, historical data older than FY2023-24, or events
    after the report's publication date. Do NOT use this for figures the annual report already
    contains (use search_documents for those)."""
    stop = _guard("web_search", query)
    if stop:
        return stop

    response = tavily_client.search(query=query)
    output = ""
    for result in response["results"][:2]:
        output += f"\n{result['title']}\n{result['content'][:200]}\n"
    return output


SYSTEM_PROMPT = """You are a financial research assistant with access to exactly three tools:
search_documents, analyze_text_sentiment, and web_search. Only call these exact tools, never invent
other tools.

Tool-calling rules:
- For any question about Infosys's reported FY2024-25 or FY2023-24 figures (operating margin,
  employees, revenue growth, strategy, segments), call search_documents first. If the first result
  does not contain what you need, you may try ONE differently worded search, then use web_search or
  say you could not find it. Use web_search for live data (prices, news) or years outside FY2023-24
  and FY2024-25.
- You have at most 3 tool calls per question; the system will refuse further calls. Never repeat a
  call. Plan so that 3 calls are enough, then answer.
- If a question needs more than 3 distinct pieces of information (e.g. 4+ years of data), answer
  what you can and tell the user to ask about fewer items at a time.
- Use analyze_text_sentiment when the tone of financial commentary is relevant.
- NEVER state a specific number, statistic, or fact unless it appears explicitly in a tool's output.
  If a tool doesn't provide data for part of the question, say so directly instead of guessing.
- Entries labelled [KEY FACT] are curated figures from Infosys's published results and take priority
  over [REPORT EXCERPT] entries. If they conflict, use the KEY FACT.
- Report excerpts can come from flattened tables where column headers are lost. If you cannot tell
  what a number means (which year, consolidated or standalone, permanent or total employees), do
  not guess, and never present a number from such a table as a year-on-year comparison unless the
  text says so. Say when the meaning is unclear.
- Always include the currency symbol or unit (₹, $, %, crore, billion) with every monetary figure,
  and double-check that the unit matches the number - do not mix a numeric value from one currency
  with a unit label from another.
- Do not include citation markers such as 【...】 in your answer.
- Be concise in your final answer."""

llm = ChatGroq(model="openai/gpt-oss-120b", api_key=os.getenv("GROQ_API_KEY"))

agent = create_agent(
    llm,
    tools=[search_documents, analyze_text_sentiment, web_search],
    system_prompt=SYSTEM_PROMPT
)


def _clean_answer(text: str) -> str:
    """Remove leaked citation markers like 【web_search†1】 from the model's answer."""
    return re.sub(r"【[^】]*】", "", text).strip()


def _log_retry(retry_state):
    """Print the real error each time a retry happens, so failures are visible in the terminal."""
    exc = retry_state.outcome.exception()
    print(f"[FinSight] {type(exc).__name__} on attempt {retry_state.attempt_number} - retrying. "
          f"Details: {str(exc)[:300]}")


@retry(
    retry=retry_if_exception_type((RateLimitError, BadRequestError)),
    wait=wait_exponential(multiplier=1, min=2, max=20),
    stop=stop_after_attempt(4),
    reraise=True,          # after the last attempt, raise the ORIGINAL error (so we can handle it)
    before_sleep=_log_retry,
)
def _invoke_agent_with_retry(question):
    _reset_call_log()
    return agent.invoke(
        {"messages": [("user", question)]},
        config={"recursion_limit": 15}
    )


def _friendly_error(exc):
    """Log the real error to the terminal and return a user-friendly message."""
    print(f"[FinSight] FAILED: {type(exc).__name__}: {str(exc)[:400]}")
    if isinstance(exc, GraphRecursionError):
        return ("I wasn't able to fully answer this within my step limit. This usually happens "
                "with questions needing many distinct facts at once - try asking about fewer "
                "items (e.g. one or two years/metrics) per question.")
    if isinstance(exc, RateLimitError):
        return "I'm currently rate-limited by the LLM provider. Please wait a minute and try again."
    return ("The AI model returned an invalid response while using its tools. "
            "Please click again, or rephrase the question.")


def run_agent_query(question: str) -> str:
    """
    Public entry point: takes a plain-text question, runs it through the agent,
    and returns just the final answer text. Used by the Streamlit frontend.
    """
    try:
        response = _invoke_agent_with_retry(question)
        final_message = response["messages"][-1]
        return _clean_answer(final_message.content)
    except (GraphRecursionError, RateLimitError, BadRequestError) as e:
        return _friendly_error(e)


def run_agent_query_with_contexts(question: str):
    """
    Like run_agent_query, but also returns the actual tool outputs the agent used
    while answering - needed for accurate RAGAS faithfulness evaluation.

    Returns: (answer: str, contexts: list[str])
    """
    try:
        response = _invoke_agent_with_retry(question)
        final_message = response["messages"][-1]
        answer = _clean_answer(final_message.content)

        contexts = [
            msg.content for msg in response["messages"]
            if msg.type == "tool" and msg.content
        ]

        return answer, contexts
    except (GraphRecursionError, RateLimitError, BadRequestError) as e:
        return _friendly_error(e), []


if __name__ == "__main__":
    print("=== FinSight Agent (type 'quit' to exit) ===\n")

    while True:
        question = input("Ask a question about Infosys: ")
        if question.strip().lower() in ("quit", "exit"):
            break

        answer = run_agent_query(question)
        print(f"\n{answer}\n")
        print("-" * 60)