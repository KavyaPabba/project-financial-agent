"""
app.py

Chat interface for the Financial Intelligence Agent.

    streamlit run scripts/app.py

Questions about numbers are answered from the structured database and the
calculator without any model. Questions that need the filings use Qdrant and
Ollama, so start them first (see README). The page shows how each question was
answered and which sources back the answer.
"""

import os
import sys
import urllib.request

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import router

st.set_page_config(page_title="Financial Intelligence Agent", page_icon="📊", layout="centered")

ROUTE_LABELS = {
    "template": "Database lookup with exact calculation",
    "sql": "Database query written by a model (unverified)",
    "rag": "Filings search (RAG)",
    "decline": "Outside what this agent covers",
    "split": "Question split into parts",
    "agent": "Tool-calling agent",
}

EXAMPLES = {
    "Look up a figure": [
        "What was JPMorgan's net income in 2025?",
        "What was Simon Property Group's dividends per share in 2025?",
    ],
    "Calculate": [
        "Which company had the highest net income as a percentage of total assets in 2024?",
        "What was JPMorgan's return on equity in 2025?",
        "What was the total of Simon Property Group's operating cash flow across 2023, 2024 and 2025?",
    ],
    "Check a false premise": [
        "Why did Simon Property Group's net income fall in 2025?",
    ],
    "Read the filings (needs Docker and Ollama)": [
        "What are the main segments of Simon Property Group?",
    ],
    "Out of scope": [
        "What will GE's revenue be in 2026?",
    ],
}


def service_up(url):
    try:
        with urllib.request.urlopen(url, timeout=2):
            return True
    except Exception:
        return False


def label_for(r):
    if "false premise corrected" in r.flags:
        return "Premise checked against the database"
    return ROUTE_LABELS.get(r.route, r.route)


def show_text(text):
    """Dollar signs would be read as maths, and single line breaks are dropped, so escape both."""
    st.markdown((text or "").replace("$", "\\$").replace("\n", "  \n"))


def answer_question(question, use_agent):
    try:
        r = router.answer(question, use_model=True, use_agent=use_agent)
    except RuntimeError:
        return {"text": "This question needs the filings search, which needs Qdrant and Ollama. "
                        "Start Docker (`docker compose up -d`) and Ollama, then ask again.",
                "label": "Services not running", "reason": "", "sources": [], "flags": []}
    except FileNotFoundError as e:
        return {"text": f"The structured database is missing. Build it first: `python3 scripts/build_xbrl_db.py`. ({e})",
                "label": "Database missing", "reason": "", "sources": [], "flags": []}
    except Exception as e:
        return {"text": f"Something went wrong while answering: {type(e).__name__}: {str(e)[:200]}",
                "label": "Error", "reason": "", "sources": [], "flags": []}
    return {"text": r.answer or "", "label": label_for(r), "reason": r.reason,
            "sources": list(r.sources or []), "flags": list(r.flags or [])}


def render_message(m):
    if m["role"] == "user":
        with st.chat_message("user"):
            st.write(m["text"])
        return
    with st.chat_message("assistant"):
        show_text(m["text"])
        st.caption(f"How this was answered: {m['label']}")
        if m.get("reason") or m.get("flags"):
            with st.expander("Routing details"):
                if m.get("reason"):
                    st.write("Why: " + m["reason"])
                if m.get("flags"):
                    st.write("Notes: " + ", ".join(m["flags"]))
        if m.get("sources"):
            with st.expander(f"Sources ({len(m['sources'])})"):
                for s in m["sources"]:
                    st.write("- " + s.replace("$", "\\$"))


if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending" not in st.session_state:
    st.session_state.pending = None

with st.sidebar:
    st.header("About")
    st.write("Answers questions about JPMorgan, GE and Simon Property Group from 36 SEC filings "
             "(10-K and 10-Q, FY2023 to FY2025) and the SEC's structured data.")
    st.subheader("How it answers")
    st.write("1. A router reads the question.\n"
             "2. Numbers come from a database and an exact calculator, with sources.\n"
             "3. Descriptive questions come from a search over the filings.\n"
             "4. A verifier corrects questions built on a false premise.\n"
             "5. Anything outside the three companies or about the future is declined.")
    st.subheader("Services")
    st.write(("🟢" if service_up("http://localhost:6333/collections") else "🔴") + " Qdrant (filings search)")
    st.write(("🟢" if service_up("http://localhost:11434/api/tags") else "🔴") + " Ollama (language models)")
    use_agent = st.toggle("Use the tool-calling agent for hard questions", value=False,
                          help="Experimental. Slower and less accurate than the rules in testing.")
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.session_state.pending = None
        st.rerun()

st.title("Financial Intelligence Agent")
st.caption("Ask about revenue, net income, assets, ratios and more for JPMorgan, GE and Simon Property Group.")

if not st.session_state.messages and not st.session_state.pending:
    st.subheader("Try a question")
    for group, qs in EXAMPLES.items():
        st.write(f"**{group}**")
        for i, q in enumerate(qs):
            if st.button(q, key=f"ex_{group}_{i}", use_container_width=True):
                st.session_state.pending = q
                st.rerun()

for m in st.session_state.messages:
    render_message(m)

typed = st.chat_input("Ask a question about the filings")
question = typed or st.session_state.pending
if question:
    st.session_state.pending = None
    user_msg = {"role": "user", "text": question}
    st.session_state.messages.append(user_msg)
    render_message(user_msg)
    with st.chat_message("assistant"):
        with st.spinner("Working on it. Filings questions can take a couple of minutes."):
            result = answer_question(question, use_agent)
    msg = {"role": "assistant", **result}
    st.session_state.messages.append(msg)
    st.rerun()
