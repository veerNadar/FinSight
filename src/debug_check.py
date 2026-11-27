import sys
import time
sys.path.append("src")

from langgraph.errors import GraphRecursionError
from embeddings import get_chroma_collection

# ---------- Part 1: do the suspicious numbers exist in the document? ----------
collection = get_chroma_collection()
all_docs = collection.get()["documents"]


def show_hits(needle, require=None, limit=3, width=90):
    hits = [d for d in all_docs if needle in d and (require is None or require in d.lower())]
    label = f"'{needle}'" + (f" (chunks that also mention '{require}')" if require else "")
    print(f"\n{label}: {len(hits)} chunk(s)")
    for d in hits[:limit]:
        i = d.find(needle)
        snippet = d[max(0, i - width): i + width].replace("\n", " ")
        print("   ...", snippet, "...")


print("=" * 70)
print("PART 1: do these numbers appear in the document?")
show_hits("22.6", require="margin")
show_hits("3,48,596")
show_hits("348,596")
show_hits("3,43,685")

# ---------- Part 2: trace the agent's steps ----------
from agent import agent


def trace(question):
    print("\n" + "=" * 70)
    print("TRACE:", question)
    seen = 0
    try:
        for state in agent.stream(
            {"messages": [("user", question)]},
            config={"recursion_limit": 25},
            stream_mode="values",
        ):
            msgs = state["messages"]
            for m in msgs[seen:]:
                if m.type == "human":
                    continue
                if m.type == "ai":
                    calls = getattr(m, "tool_calls", None)
                    if calls:
                        for call in calls:
                            print(f"AI -> calls {call['name']} with {call['args']}")
                    if m.content:
                        print("AI says:", str(m.content)[:300])
                elif m.type == "tool":
                    print("TOOL returned:", str(m.content)[:250].replace("\n", " "), "...")
            seen = len(msgs)
    except GraphRecursionError:
        print(">>> HIT THE STEP LIMIT")
    except Exception as e:
        print(">>> ERROR:", type(e).__name__, str(e)[:300])


if __name__ == "__main__":
    for run in range(3):
        trace("What was Infosys's operating margin in FY2024-25?")
        time.sleep(20)  # pause between runs to avoid Groq rate limits