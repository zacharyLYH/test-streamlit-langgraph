from __future__ import annotations

import base64

import httpx
import streamlit as st

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="LangGraph Agent",
    page_icon="🕸️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BACKEND_URL: str = "http://127.0.0.1:8000"
MODEL_LABEL: str = "openai/gpt-4o-mini"

# ---------------------------------------------------------------------------
# Session state init
# ---------------------------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = None
if "run_history" not in st.session_state:
    st.session_state.run_history = []

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("🕸️ LangGraph Agent")
    st.caption("Core features demo — LangGraph + Streamlit + OpenRouter")

    st.divider()

    st.subheader("Model")
    st.code(MODEL_LABEL, language=None)

    st.subheader("Thread")
    st.session_state.thread_id = st.text_input(
        "Thread ID",
        value=st.session_state.thread_id or "",
        placeholder="auto-generated if empty",
    )

    st.divider()

    if st.button("🗑️ Clear conversation", use_container_width=True):
        if st.session_state.thread_id:
            try:
                httpx.delete(f"{BACKEND_URL}/api/thread/{st.session_state.thread_id}", timeout=5.0)
            except httpx.ConnectError:
                pass
        st.session_state.messages = []
        st.session_state.thread_id = ""
        st.session_state.run_history = []
        st.rerun()

    st.divider()

    with st.expander("🛠️ Available tools"):
        try:
            resp: httpx.Response = httpx.get(f"{BACKEND_URL}/api/tools", timeout=5.0)
            if resp.status_code == 200:
                tools = resp.json()
                for t in tools:
                    st.markdown(f"**{t['name']}** — {t['description']}")
                    st.divider()
        except httpx.ConnectError:
            st.warning("Backend not reachable")

    with st.expander("📊 Run history"):
        if st.session_state.run_history:
            for run in reversed(st.session_state.run_history):
                cols = st.columns([1, 1, 1])
                cols[0].metric("Node", run["node"])
                cols[1].metric("Tokens", run["token_usage"].get("total_tokens", 0))
                if run.get("tool_calls"):
                    cols[2].metric("Tools", len(run["tool_calls"]))
                if run.get("tool_calls"):
                    for tc in run["tool_calls"]:
                        st.markdown(f"**{tc['name']}**")
                        st.json(tc)
                st.divider()
        else:
            st.info("No runs yet")

# ---------------------------------------------------------------------------
# Main area — tabs
# ---------------------------------------------------------------------------

tab_chat, tab_debug = st.tabs(["💬 Chat", "🔍 Debug"])

with tab_chat:
    st.header("Agent Chat")

    for msg in st.session_state.messages:
        avatar = "🧑" if msg["role"] == "user" else "🤖"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])
            if msg.get("image") and msg.get("image_media_type"):
                st.image(
                    base64.b64decode(msg["image"]),
                    caption="Attached image",
                    use_container_width=True,
                )
            if msg.get("tool_calls"):
                with st.expander(f"🔧 {len(msg['tool_calls'])} tool call(s)"):
                    for tc in msg["tool_calls"]:
                        st.code(f"{tc['name']}({tc['args']})", language="python")
                        if tc.get("result"):
                            st.caption(f"Result: {tc['result']}")
            if msg.get("node"):
                st.caption(f"Routed via: `{msg['node']}` | Tokens: {msg.get('total_tokens', '?')}")

    col_input, col_upload = st.columns([3, 1])
    with col_upload:
        uploaded_file = st.file_uploader(
            "Attach image",
            type=["jpg", "jpeg", "png", "gif", "webp"],
            accept_multiple_files=False,
            key="image_uploader",
        )
        if uploaded_file is not None:
            if uploaded_file.size > 10 * 1024 * 1024:
                st.error("Image must be ≤ 10 MB")
                uploaded_file = None
            else:
                st.image(uploaded_file, caption="Attached image", use_container_width=True)

    with col_input:
        user_input: str | None = st.chat_input("Ask me anything — math, code, or general…")

    if user_input:
        image_b64: str | None = None
        image_media_type: str | None = None
        if uploaded_file is not None:
            image_b64 = base64.b64encode(uploaded_file.read()).decode("utf-8")
            image_media_type = uploaded_file.type

        st.session_state.messages.append({
            "role": "user",
            "content": user_input,
            "image": image_b64,
            "image_media_type": image_media_type,
        })
        with st.chat_message("user", avatar="🧑"):
            st.markdown(user_input)
            if uploaded_file is not None:
                st.image(uploaded_file, caption="Attached image", use_container_width=True)

        with st.chat_message("assistant", avatar="🤖"):
            with st.status("Thinking…", expanded=True) as status:
                try:
                    st.write("Sending to backend…")
                    payload: dict = {
                        "message": user_input,
                        "thread_id": st.session_state.thread_id or None,
                    }
                    if image_b64 and image_media_type:
                        payload["image"] = image_b64
                        payload["image_media_type"] = image_media_type
                    resp = httpx.post(
                        f"{BACKEND_URL}/api/chat",
                        json=payload,
                        timeout=60.0,
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        reply: str = data["reply"]
                        run_meta: dict = data.get("run", {})
                        tool_calls: list = run_meta.get("tool_calls", [])

                        st.write(f"Routed via: `{run_meta.get('node', '?')}`")
                        status.update(label="Done!", state="complete", expanded=False)
                    else:
                        status.update(label="Error", state="error")
                        st.error(f"Backend error {resp.status_code}: {resp.text}")
                        tool_calls = []
                        reply = ""
                        data = {}
                except httpx.ConnectError:
                    status.update(label="Connection failed", state="error")
                    st.error("Could not connect to backend. Is it running on port 8000?")
                    tool_calls = []
                    reply = ""
                    data = {}

            if reply:
                st.markdown(reply)

            if tool_calls:
                with st.expander(f"🔧 {len(tool_calls)} tool call(s)"):
                    for tc in tool_calls:
                        st.code(f"{tc['name']}({tc['args']})", language="python")
                        if tc.get("result"):
                            st.caption(f"Result: {tc['result']}")

            if data:
                st.session_state.thread_id = data.get("thread_id", st.session_state.thread_id)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": reply,
                    "node": data.get("run", {}).get("node"),
                    "total_tokens": data.get("run", {}).get("token_usage", {}).get("total_tokens"),
                    "tool_calls": tool_calls,
                })
                st.session_state.run_history.append({
                    "node": data.get("run", {}).get("node", "?"),
                    "token_usage": data.get("run", {}).get("token_usage", {}),
                    "tool_calls": tool_calls,
                })

with tab_debug:
    st.header("Debug Info")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Messages", len(st.session_state.messages))
    with col2:
        st.metric("Runs", len(st.session_state.run_history))
    with col3:
        total_tokens: int = sum(
            r.get("token_usage", {}).get("total_tokens", 0) for r in st.session_state.run_history
        )
        st.metric("Total tokens", total_tokens)

    if st.session_state.run_history:
        st.subheader("Raw run history")
        st.json(st.session_state.run_history)

    if st.session_state.messages:
        st.subheader("Raw message history")
        st.json(st.session_state.messages)

    st.subheader("Backend health")
    if st.button("Check health"):
        try:
            health = httpx.get(f"{BACKEND_URL}/health", timeout=5.0).json()
            st.json(health)
        except httpx.ConnectError:
            st.error("Backend not reachable")
