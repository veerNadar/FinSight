import sys
sys.path.append("src")

import streamlit as st
from agent import run_agent_query

st.set_page_config(page_title="FinSight", page_icon="📊", layout="centered")

st.title("📊 FinSight")
st.caption("An AI research agent for Infosys financial data — combines document search, sentiment analysis, and live web data.")

# Cache the agent's heavy startup (loading FinBERT, embeddings, etc.) so it only
# happens once per session, not on every single question asked.
@st.cache_resource
def get_agent_ready():
    # Just importing agent.py at the top of this file already triggers model loading,
    # so this function exists mainly to give Streamlit something to cache against.
    return True

get_agent_ready()

question = st.text_input("Ask a question about Infosys:", placeholder="e.g. What was Infosys's operating margin in FY2024-25?")

if st.button("Ask FinSight", type="primary"):
    if question.strip():
        with st.spinner("Researching..."):
            answer = run_agent_query(question)
        st.markdown("### Answer")
        st.markdown(answer)
    else:
        st.warning("Please enter a question first.")

st.divider()
st.caption("Note: This tool covers Infosys's FY2024-25 annual report plus live web search. "
           "It may occasionally struggle with questions requiring many distinct facts at once.")