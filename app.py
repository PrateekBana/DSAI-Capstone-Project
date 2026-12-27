
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from guards import guard
from rag import make_chunks, embed_chunks, make_answer


OUTPUT = Path("outputs")
ARTICLES_FILE = Path("data/kb_articles.csv")


@st.cache_resource
def load_chunk_store():
    articles = pd.read_csv(ARTICLES_FILE).fillna("")
    chunks = make_chunks(articles)
    embeddings = {
        name: embed_chunks(items)
        for name, items in chunks.items()
    }
    return chunks, embeddings


def load_choice():
    with open(
        OUTPUT / "rag_choice.json",
        encoding="utf-8",
    ) as f:
        return json.load(f)


def answer_question(question):
    choice = load_choice()
    chunks, embeddings = load_chunk_store()

    strategy = choice["strategy"]

    return make_answer(
        question,
        chunks[strategy],
        embeddings[strategy],
        int(choice["k"]),
        float(choice["threshold"]),
    )


FALLBACK = "I don't have the information. Please contact support."
REFUSAL = "I can only help with telecom questions."


st.title("Airtel Care and Retention Desk")

if "history" not in st.session_state:
    st.session_state.history = []

question = st.text_input(
    "Ask the care desk",
    key="question",
)

if st.button("Ask", key="ask"):
    decision = guard(question)

    if decision != "allow":
        outcome = "Blocked: " + decision
        st.warning(outcome)

    else:
        answer = answer_question(question)

        if answer in (FALLBACK, REFUSAL):
            outcome = answer
            st.error(answer)
        else:
            outcome = answer
            st.success(answer)

    st.session_state.history.append({
        "question": question,
        "outcome": outcome,
    })


st.sidebar.title("Conversation history")

for item in st.session_state.history:
    st.sidebar.markdown(
        "**Question:** " + item["question"]
    )
    st.sidebar.markdown(
        "**Outcome:** " + item["outcome"]
    )
    st.sidebar.divider()
