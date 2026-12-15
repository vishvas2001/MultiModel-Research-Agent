import json
import os

import requests
import streamlit as st

API = os.getenv("RESEARCH_API", "http://localhost:8000")
st.set_page_config(page_title="Private-Pulse Research Agent")
st.title("Private-Pulse Research Agent")

with st.sidebar:
    file = st.file_uploader("Research PDF", type=["pdf"])
    if file and st.button("Index PDF"):
        try:
            response = requests.post(
                f"{API}/api/upload",
                files={"file": (file.name, file.getvalue())},
                timeout=300,
            )
            if response.ok:
                st.success(response.json()["status"].replace("_", " ").capitalize())
            else:
                st.error(response.json().get("detail", "Upload failed."))
        except (requests.RequestException, ValueError) as exc:
            st.error(str(exc))


def display(answer, citations):
    st.text(answer)
    for doc in citations:
        if doc["page"] is None:
            if doc["source"].startswith(("https://", "http://")):
                st.link_button(doc["title"], doc["source"])
        else:
            st.caption(f"{doc['source']}, page {doc['page']}")
        st.text(doc["text"])


messages = st.session_state.setdefault("messages", [])
for msg in messages:
    with st.chat_message(msg["role"]):
        display(msg["content"], msg.get("citations", []))

query = st.chat_input("Ask a research question")
if query and query.strip():
    messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.text(query)
    with st.chat_message("assistant"):
        # Clicking reruns the script and exits the streaming response context.
        cancel = st.empty()
        cancel.button(
            "Cancel request",
            on_click=lambda: messages.append(
                {"role": "assistant", "content": "Request cancelled."}
            ),
        )
        status = st.empty()
        answer = None
        try:
            with requests.post(
                f"{API}/api/chat/stream",
                json={"query": query},
                stream=True,
                timeout=300,
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line.startswith(b"data: "):
                        continue
                    item = json.loads(line[6:])
                    if item["type"] == "error":
                        raise ValueError(item["content"])
                    if item["type"] == "log":
                        status.caption(item["content"])
                    if item["type"] == "token":
                        answer = item
                    if item["type"] == "done" and answer is not None:
                        messages.append(
                            {
                                "role": "assistant",
                                "content": answer["content"],
                                "citations": answer["citations"],
                            }
                        )
                        display(answer["content"], answer["citations"])
                        break
                else:
                    raise ValueError("Connection closed before completion.")
        except (requests.RequestException, ValueError) as exc:
            messages.append({"role": "assistant", "content": f"Request failed: {exc}"})
            st.error(str(exc))
        finally:
            status.empty()
            cancel.empty()
