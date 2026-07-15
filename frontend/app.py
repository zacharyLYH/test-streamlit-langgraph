# frontend/app.py
import streamlit as st
import httpx

st.set_page_config(page_title="Math Tutor UI", page_icon="🧮")
st.title("Math Tutor Frontend")

user_input = st.chat_input("Ask a math question (e.g., Explain $x = -\\frac{b}{2a}$)...")

if user_input:
    with st.chat_message("user"):
        st.markdown(user_input) # Streamlit renders LaTeX natively out-of-the-box

    with st.chat_message("assistant"):
        try:
            # Fire an HTTP POST request to the decoupled backend microservice
            response = httpx.post(
                "http://127.0.0.1:8000/api/chat",
                json={"message": user_input, "thread_id": "session_test_123"},
                timeout=10.0
            )
            if response.status_code == 200:
                reply_data = response.json()
                st.markdown(reply_data["reply"])
            else:
                st.error(f"Backend returned error code: {response.status_code}")
        except httpx.ConnectError:
            st.error("Could not connect to the Backend server. Is it running on port 8000?")