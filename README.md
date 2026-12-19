# FinSight: Autonomous Financial Research Agent

An AI research assistant that answers financial questions about Infosys. Instead of answering from model memory, it first looks things up: it searches a 360-page annual report and, when needed, the live web. Then an LLM writes a grounded answer.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![LangChain](https://img.shields.io/badge/LangChain-agent-green)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-red)

## Demo

![FinSight demo](docs/demo.png)

## What it does

- **RAG over a 360-page report:** 1,314 chunks embedded locally and stored in ChromaDB, reranked with Cohere.
- **Agent with tools:** the LLM chooses between `search_documents`, `analyze_text_sentiment` (FinBERT) and `web_search` (Tavily).
- **Guardrails in code:** a hard 3-tool-call budget, retries with exponential backoff, and graceful error messages.
- **Evaluated:** 10-question tiered test set checked against sources, plus RAGAS scoring.

## How it works

Question → Agent (gpt-oss-120b on Groq) → one of:
`search_documents` (ChromaDB → Cohere rerank → top 2) | `analyze_text_sentiment` (FinBERT) | `web_search` (Tavily)
→ LLM writes the final answer from tool output only.

## Tech stack

| Layer       | Tool                                                                         |
| ----------- | ---------------------------------------------------------------------------- |
| PDF parsing | PyMuPDF                                                                      |
| Chunking    | LangChain RecursiveCharacterTextSplitter + tiktoken (300 tokens, 50 overlap) |
| Embeddings  | sentence-transformers all-MiniLM-L6-v2 (local, CPU)                          |
| Vector DB   | ChromaDB                                                                     |
| Reranker    | Cohere rerank-english-v3.0                                                   |
| Sentiment   | FinBERT (ProsusAI/finbert)                                                   |
| LLM         | openai/gpt-oss-120b via Groq                                                 |
| Web search  | Tavily                                                                       |
| Agent       | LangChain + LangGraph (ReAct)                                                |
| Evaluation  | RAGAS                                                                        |
| Frontend    | Streamlit                                                                    |

## Results

- **Manual test:** 8 solid answers, 2 partial, no wrong facts among answers checked against sources.
- **RAGAS:** faithfulness 1.00, answer relevancy 0.80 on 7 of 8 queries.
- **Caveats:** the judge model is the same as the generator, 7 curated fact cards are in the knowledge base, and the sample is small.

## Engineering decisions

- **Found wrong answers by checking sources.** Operating margin came back as 22.6% instead of 21.1%. Cause: flattened PDF tables lose their column headers. Fix: curated fact cards plus labelled retrieval.
- **Enforced the tool budget in code.** The agent ignored a "max 3 calls" prompt rule and made about 15 searches, so a code-level guard now refuses extra calls.
- **Fixed my own evaluation bug.** My first RAGAS run gave faithfulness 0.00 because I scored against a separate retrieval instead of what the agent used.

## Run it locally

```bash
git clone https://github.com/veerNadar/finsight.git
cd finsight
conda create -n finsight python=3.11
conda activate finsight
pip install -r requirements.txt
```

1. Copy `.env.example` to `.env` and add your Groq, Cohere and Tavily API keys.
2. Put the Infosys annual report PDF in `data/raw/`.
3. Build the database with the ingestion and embedding code in `src/`, then run `python src/add_key_facts.py`.
4. Start the app: `streamlit run app.py`

## Limitations

- One document plus 7 fact cards; facts outside the cards depend on raw PDF chunks.
- PDF tables are flattened during extraction.
- Some compound questions get partial answers.
- Web-sourced numbers are not independently verified.

## Roadmap

Table-aware PDF extraction, hybrid search, FastAPI backend, PostgreSQL history, Docker and deployment.
