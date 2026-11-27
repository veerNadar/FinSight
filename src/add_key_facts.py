import sys
sys.path.append("src")

from embeddings import load_embedding_model, embed_chunks, get_chroma_collection

# Curated "fact cards": clean, labelled sentences from Infosys's published FY2024-25 results.
# They exist because plain-text PDF extraction flattens tables and loses column headers.
# Every card starts with "KEY FACT:" - agent.py relies on this prefix.
KEY_FACTS = [
    "KEY FACT: Infosys operating margin (operating profit margin) for FY2024-25, the year ended March 31, 2025, was 21.1% on a consolidated basis, up 0.5% from 20.7% in FY2023-24.",
    "KEY FACT: Infosys revenue growth for FY2024-25 was 6.1% in rupee terms (revenues of ₹1,62,990 crore). In US dollar terms, FY2024-25 revenue was $19,277 million, growth of 3.9% as reported and 4.2% in constant currency.",
    "KEY FACT: How many employees does Infosys have? Infosys total employees (headcount, workforce) were 3,23,578 as of March 31, 2025, compared with 3,17,240 as of March 31, 2024. The sustainability (BRSR) table shows a larger total of 3,48,596 because it adds 25,018 employees other than permanent (3,23,578 + 25,018). The other figures in that table, 2,17,126 and 1,31,470, are a split of the 3,48,596 total (about 62.3% and 37.7%) and are NOT year-on-year headcounts.",
    "KEY FACT: Infosys return on equity (ROE) for FY2024-25 was 29.0%.",
    "KEY FACT: Infosys dividend for FY2024-25 was ₹43 per share in total (interim ₹21 plus final ₹22), 13.2% higher than the previous year.",
    "KEY FACT: Infosys free cash flow for FY2024-25 was $4,088 million ($4.1 billion), the highest ever and up 41.8% year on year. Large deal total contract value (TCV) was $11.6 billion, of which 56% was net new.",
    "KEY FACT: Infosys annual revenue in US$ million by fiscal year (years end March 31): FY2020 12,780; FY2021 13,561; FY2022 16,311; FY2023 18,212; FY2024 18,562; FY2025 19,277.",
]


def main():
    model = load_embedding_model()
    collection = get_chroma_collection()

    ids = [f"fact_{i}" for i in range(len(KEY_FACTS))]
    embeddings = embed_chunks(KEY_FACTS, model)

    # upsert overwrites cards with the same id, so re-running never creates duplicates
    collection.upsert(
        ids=ids,
        embeddings=embeddings.tolist(),
        documents=KEY_FACTS,
        metadatas=[{"source": "curated_key_facts"} for _ in KEY_FACTS],
    )
    print("Collection now holds", collection.count(), "entries (expected 1321)")


if __name__ == "__main__":
    main()