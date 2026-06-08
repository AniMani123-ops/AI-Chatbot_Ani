import os
import time
import sqlite3
import uuid
import streamlit as st
from agent import AgentWorkflow
from langchain_core.messages import HumanMessage, AIMessage
from streamlit_mic_recorder import mic_recorder
from voice import transcribe_audio_bytes, text_to_speech_bytes

def init_title_db():
    conn = sqlite3.connect("checkpoints.db")
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS thread_titles (
            thread_id TEXT PRIMARY KEY,
            title TEXT
        )
    """)
    conn.commit()
    conn.close()

def get_thread_titles_map():
    init_title_db()
    conn = sqlite3.connect("checkpoints.db")
    cursor = conn.cursor()
    cursor.execute("SELECT thread_id, title FROM thread_titles")
    mapping = {row[0]: row[1] for row in cursor.fetchall()}
    conn.close()
    return mapping

def save_thread_title(thread_id, text):
    init_title_db()
    clean_title = text[:35] + "..." if len(text) > 35 else text
    conn = sqlite3.connect("checkpoints.db")
    cursor = conn.cursor()
    cursor.execute("INSERT OR IGNORE INTO thread_titles (thread_id, title) VALUES (?, ?)", (thread_id, clean_title))
    conn.commit()
    conn.close()

def get_historical_thread_ids():
    db_path = "checkpoints.db"
    if not os.path.exists(db_path):
        return ["default_session"]
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT DISTINCT thread_id FROM checkpoints")
        threads = [row[0] for row in cursor.fetchall()]
        conn.close()
        return threads if threads else ["default_session"]
    except Exception:
        return ["default_session"]

st.set_page_config(page_title="Fidelis AI Support", page_icon="🤖", layout="wide")

if "agent_graph" not in st.session_state:
    st.session_state["agent_graph"] = AgentWorkflow.compile_graph()

if "active_thread_id" not in st.session_state:
    st.session_state["active_thread_id"] = "default_session"

st.title("Assistant-Fidelis-AI")

with st.sidebar:
    st.header("🎛️ Control Panel")
    
    if st.button("➕ Start New Chat Session", use_container_width=True):
        new_id = f"chat_{uuid.uuid4().hex[:8]}"
        st.session_state["active_thread_id"] = new_id
        st.rerun()
        
    st.write("---")
    st.subheader("📁 Conversation History")
    
    existing_sessions = get_historical_thread_ids()
    titles_map = get_thread_titles_map()
    
    if st.session_state["active_thread_id"] not in existing_sessions:
        existing_sessions.insert(0, st.session_state["active_thread_id"])
        
    selected_thread = st.selectbox(
        "Select a previous conversation:",
        options=existing_sessions,
        index=existing_sessions.index(st.session_state["active_thread_id"]),
        format_func=lambda x: titles_map.get(x, f"💬 New Chat ({x[:7]})" if "chat_" in x else "💬 Default Session")
    )
    
    if selected_thread != st.session_state["active_thread_id"]:
        st.session_state["active_thread_id"] = selected_thread
        st.rerun()

    st.write(f"**Current Thread:** `{st.session_state['active_thread_id']}`")
    st.write("---")
    
    # DOCUMENT INTAKE COMPONENT
    st.subheader("📁 Context Document Upload")
    uploaded_file = st.file_uploader("Inject temporary context (.txt)", type=["txt"])
    uploaded_context = ""
    if uploaded_file is not None:
        uploaded_context = uploaded_file.read().decode("utf-8")
        st.success("File context successfully loaded into session memory!")
    
    st.write("---")
    st.write("Choose your preferred interaction method below:")
    voice_mode_enabled = st.toggle("🎤 Enable Voice Chat Mode", value=False)
    st.caption("Toggle to switch between typing text or speaking your requests.")

thread_config = {"configurable": {"thread_id": st.session_state["active_thread_id"]}}
graph_snapshot = st.session_state["agent_graph"].get_state(thread_config)

if graph_snapshot and "messages" in graph_snapshot.values:
    st.session_state["messages"] = graph_snapshot.values["messages"]
else:
    st.session_state["messages"] = []

if not st.session_state["messages"]:
    st.markdown("""
    <div style="background-color:#1e1e24; padding:25px; border-radius:10px; margin-top:20px; border: 1px solid #31333f;">
        <h2 style="margin-top:0; color:#ff4b4b;">👋 Welcome to Assistant-Fidelis-AI</h2>
        <p style="font-size:1.1em;">I am your intelligent assistant grounded in your custom policy framework. You can talk to me via text or switch to voice mode in the control panel.</p>
        <hr style="border: 0; border-top: 1px solid #31333f; margin: 15px 0;">
        <p><strong>Suggested topics to get started:</strong></p>
        <ul>
            <li><em>What are the core requirements for the Information Sciences major?</em></li>
            <li><em>Tell me about the structure of the four-year Bachelor of Science degree.</em></li>
            <li><em>Can you search for university resource allocation policy details?</em></li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

for message in st.session_state["messages"]:
    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.markdown(message.content)
    elif isinstance(message, AIMessage):
        if message.content:
            st.markdown(message.content)

user_query = None

if not voice_mode_enabled:
    if text_input := st.chat_input("Type your support question here..."):
        user_query = text_input
else:
    st.write("---")
    st.write("👉 **Press the microphone button to start recording your question:**")
    audio_record = mic_recorder(
        start_prompt="🔴 Click to Start Speaking",
        stop_prompt="⏹️ Click to Stop & Send",
        just_once=True,
        key=f"live_voice_{st.session_state['active_thread_id']}"
    )
    
    if audio_record and "bytes" in audio_record:
        with st.spinner("🧠 Converting speech to text via Groq Whisper..."):
            try:
                user_query = transcribe_audio_bytes(audio_record["bytes"])
                st.info(f"🗣️ Captured Transcription: \"{user_query}\"")
            except Exception as e:
                st.error(f"Could not process voice sample: {e}")

if user_query:
    if st.session_state["active_thread_id"] not in titles_map:
        save_thread_title(st.session_state["active_thread_id"], user_query)
        
    with st.chat_message("user"):
        st.markdown(user_query)
        
    with st.chat_message("assistant"):
        with st.spinner("Analyzing data logs..."):
            start_time = time.time()
            
            # FORMATTED CONTEXT INJECTION ROUTINE
            if uploaded_context:
                graph_input_string = (
                    f"--- ATTACHED CONTEXT DOCUMENT ---\n{uploaded_context}\n\n"
                    f"--- USER PROMPT ---\n{user_query}"
                )
            else:
                graph_input_string = user_query
            
            result = st.session_state["agent_graph"].invoke(
                {"messages": [HumanMessage(content=graph_input_string)]},
                config=thread_config
            )
            
            execution_latency = time.time() - start_time
            final_reply = result["messages"][-1].content
            st.markdown(final_reply)
            
            retrieved_chunks = []
            for msg in result.get("messages", []):
                if msg.type == "tool" and msg.name == "fidelis_knowledge_search":
                    if msg.content not in retrieved_chunks:
                        retrieved_chunks.append(msg.content)
            
            if retrieved_chunks:
                with st.expander("🔍 View Grounded RAG Source Documentation"):
                    unique_lines = list(dict.fromkeys(retrieved_chunks))
                    for idx, chunk_text in enumerate(unique_lines, 1):
                        st.markdown(f"**Knowledge Fragment [{idx}]:**")
                        st.caption(chunk_text)
            
            if voice_mode_enabled:
                try:
                    audio_bytes_io = text_to_speech_bytes(final_reply)
                    st.audio(audio_bytes_io, format="audio/mp3", autoplay=True)
                except Exception as e:
                    st.caption(f"⚠️ Audio fallback triggered: {e}")
                    
    with st.sidebar:
        st.subheader("📊 System Telemetry")
        st.metric(label="Inference Latency", value=f"{execution_latency:.2f} seconds")
        st.metric(label="LLM Brain Engine", value="Llama-3.3-70B (Groq)")