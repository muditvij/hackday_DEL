import streamlit as st
import os
import io
import json
import pandas as pd
from pydantic import BaseModel, Field
from typing import List, Optional, Tuple, Dict, Any
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# Import backend modules
from router import GeminiRouter, clean_and_parse_json
from profiler import profile_dataset, get_df_preview
from rag import DictionaryRAGIndex
from executor import execute_pandas_query

# Pydantic schemas for Gemini Structured Output (Schema generation)
class ColumnMetadata(BaseModel):
    column_name: str = Field(description="Exact case-sensitive name of the column in the dataset")
    business_title: str = Field(description="A clean, business-friendly Title Case name for the column")
    description: str = Field(description="A clear, professional, one-sentence business definition of what this column represents")
    logical_type: str = Field(description="Logical classification, e.g., Primary Key, Foreign Key, Temporal, Status Code, Categorical, Numeric, Text, Identifier")
    is_pii: bool = Field(description="True if the column contains Personally Identifiable Information (like names, emails, phones, SSNs, IPs)")
    pii_category: Optional[str] = Field(None, description="Category of PII if is_pii is True (e.g., Contact Info, Financial, Identity), else null")
    data_quality_warning: Optional[str] = Field(None, description="A brief warning if the sample data indicates quality issues (e.g., high nulls, malformed formats, outliers), else null")

class DataDictionarySchema(BaseModel):
    columns: List[ColumnMetadata]

# Pydantic schemas for Gemini Chat Agent Reasoning (Dual Schema/Data Mode)
class AgentDecision(BaseModel):
    is_data_query: bool = Field(description="True if answering requires inspecting, aggregation, calculations, counts, filters, or looking up row values in the dataset 'df'. False if it is a general question about schema column names, PII flags, titles, descriptions, or logical types.")
    pandas_code: Optional[str] = Field(None, description="If is_data_query is True, write the precise single-expression or short script of Python/Pandas to execute on the local DataFrame named 'df' to answer the question. Example: `df['monthly_spend'].mean()`, `df.loc[df['monthly_spend'].idxmax()]`, `df[df['account_status'] == 'Suspended']`. If is_data_query is False, leave this null.")
    direct_response: Optional[str] = Field(None, description="If is_data_query is False, write the direct conversational response to the user's schema query. If is_data_query is True, write a brief conversational summary of what code you are generating.")

class AgentStep(BaseModel):
    thought: str = Field(description="Internal thought process explaining what you need to do next and why.")
    action: str = Field(description="The action to take. Must be one of: 'search_dictionary', 'execute_pandas_query', 'get_dataset_schema', 'save_dataset_changes', 'respond'.")
    action_input: str = Field(description="The input string to feed into the tool. For search_dictionary, a search query. For execute_pandas_query, python pandas code. For get_dataset_schema or save_dataset_changes, keep empty. For respond, the final conversational response to the user.")


# Page configuration
st.set_page_config(
    page_title="LexiData AI — Intelligent Data Dictionary Agent",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');

/* Typography & Layout Reset */
html, body, [class*="css"] {
    font-family: 'Outfit', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

/* Obsidian Space theme container styles */
.stApp {
    background: linear-gradient(135deg, #090c15 0%, #111424 50%, #07090f 100%) !important;
    color: #f3f4f6 !important;
}

/* Hide Streamlit components */
header {
    background-color: transparent !important;
}
footer {
    visibility: hidden !important;
}

/* Custom Gradient Header Text */
.glow-text {
    background: linear-gradient(135deg, #a5b4fc 0%, #c084fc 50%, #818cf8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 800;
}

/* Glassmorphic Container Cards */
.glass-card {
    background: rgba(17, 24, 39, 0.45);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1.2rem;
    box-shadow: 0 10px 40px 0 rgba(0, 0, 0, 0.3);
    transition: transform 0.3s cubic-bezier(0.4, 0, 0.2, 1), border-color 0.3s ease, box-shadow 0.3s ease;
}
.glass-card:hover {
    transform: translateY(-3px);
    border-color: rgba(139, 92, 246, 0.4);
    box-shadow: 0 15px 45px 0 rgba(139, 92, 246, 0.15);
}

/* Glowing Badges */
.badge {
    display: inline-block;
    padding: 4px 10px;
    border-radius: 8px;
    font-size: 0.75rem;
    font-weight: 600;
    margin-right: 6px;
    margin-bottom: 6px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    box-shadow: 0 2px 8px rgba(0,0,0,0.2);
}
.badge-pii {
    background: rgba(239, 68, 68, 0.15);
    color: #f87171;
    border: 1px solid rgba(239, 68, 68, 0.3);
}
.badge-type {
    background: rgba(139, 92, 246, 0.15);
    color: #c084fc;
    border: 1px solid rgba(139, 92, 246, 0.3);
}
.badge-warning {
    background: rgba(245, 158, 11, 0.15);
    color: #fbbf24;
    border: 1px solid rgba(245, 158, 11, 0.3);
}
.badge-default {
    background: rgba(59, 130, 246, 0.15);
    color: #60a5fa;
    border: 1px solid rgba(59, 130, 246, 0.3);
}

/* Sidebar Styling overrides */
section[data-testid="stSidebar"] {
    background-color: #0b0e17 !important;
    border-right: 1px solid rgba(255, 255, 255, 0.05) !important;
}

.sidebar-status-box {
    background: rgba(139, 92, 246, 0.05);
    border: 1px solid rgba(139, 92, 246, 0.2);
    border-radius: 12px;
    padding: 12px;
    margin-bottom: 16px;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
}

/* Tabs styling */
button[data-baseweb="tab"] {
    border-radius: 10px !important;
    background-color: rgba(255, 255, 255, 0.02) !important;
    border: 1px solid rgba(255, 255, 255, 0.05) !important;
    color: #9ca3af !important;
    padding: 10px 20px !important;
    margin-right: 8px !important;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
}
button[data-baseweb="tab"]:hover {
    background-color: rgba(139, 92, 246, 0.1) !important;
    color: #c084fc !important;
    border-color: rgba(139, 92, 246, 0.3) !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(135deg, rgba(139, 92, 246, 0.25) 0%, rgba(99, 102, 241, 0.25) 100%) !important;
    color: #ffffff !important;
    border-color: rgba(139, 92, 246, 0.6) !important;
    box-shadow: 0 0 15px rgba(139, 92, 246, 0.25) !important;
}

/* Custom premium buttons */
.stButton > button {
    background: linear-gradient(135deg, #6d28d9 0%, #4f46e5 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    padding: 10px 24px !important;
    box-shadow: 0 4px 15px 0 rgba(109, 40, 217, 0.25) !important;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 24px 0 rgba(109, 40, 217, 0.45) !important;
    color: white !important;
}
.stButton > button:active {
    transform: translateY(0px) !important;
}

/* Sub-card statistics layout */
.stat-box {
    text-align: center;
    padding: 12px;
    background: rgba(255, 255, 255, 0.02);
    border-radius: 10px;
    border: 1px solid rgba(255, 255, 255, 0.06);
    box-shadow: inset 0 2px 4px rgba(0,0,0,0.1);
}
.stat-val {
    font-size: 1.6rem;
    font-weight: 700;
    color: #a78bfa;
}
.stat-label {
    font-size: 0.75rem;
    color: #9ca3af;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

/* Custom Scrollbars */
::-webkit-scrollbar {
    width: 8px;
    height: 8px;
}
::-webkit-scrollbar-track {
    background: rgba(255, 255, 255, 0.01);
}
::-webkit-scrollbar-thumb {
    background: rgba(139, 92, 246, 0.25);
    border-radius: 10px;
}
::-webkit-scrollbar-thumb:hover {
    background: rgba(139, 92, 246, 0.45);
}
</style>
""", unsafe_allow_html=True)

# --- Session State Initialization ---
if 'api_keys_str' not in st.session_state:
    st.session_state.api_keys_str = os.environ.get("GEMINI_API_KEYS", "")

if 'fallback_logs' not in st.session_state:
    st.session_state.fallback_logs = []

if 'data_dictionary' not in st.session_state:
    st.session_state.data_dictionary = None

if 'schema_digest' not in st.session_state:
    st.session_state.schema_digest = None

if 'rag_index' not in st.session_state:
    st.session_state.rag_index = None

if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

if 'uploaded_file_name' not in st.session_state:
    st.session_state.uploaded_file_name = None

if 'uploaded_file_bytes' not in st.session_state:
    st.session_state.uploaded_file_bytes = None

if 'df' not in st.session_state:
    st.session_state.df = None

# --- Decoupled Router Provider ---
def get_router() -> GeminiRouter:
    keys_list = [k.strip() for k in st.session_state.api_keys_str.split(",") if k.strip()]
    
    def log_callback(message: str, model: str, key_idx: int, is_warning: bool):
        log_entry = {
            "time": pd.Timestamp.now().strftime("%H:%M:%S"),
            "msg": message,
            "is_warning": is_warning,
            "model": model,
            "key_idx": key_idx
        }
        st.session_state.fallback_logs.append(log_entry)
        if len(st.session_state.fallback_logs) > 50:
            st.session_state.fallback_logs.pop(0)

    if 'router' not in st.session_state:
        st.session_state.router = GeminiRouter(
            api_keys=keys_list,
            on_status_change=log_callback
        )
    else:
        st.session_state.router.update_keys(keys_list)
        st.session_state.router.on_status_change = log_callback
        
    return st.session_state.router

router = get_router()

# --- Agent Tools & Reasoning Loop ---

def tool_search_dictionary(query: str) -> str:
    """Searches the data dictionary and returns matching columns formatted as text."""
    if not st.session_state.data_dictionary:
        return "Error: No data dictionary has been compiled yet. Please upload a dataset and click 'Compile AI Data Dictionary' in Tab 1."
    
    rag_idx = st.session_state.rag_index
    if rag_idx is None:
        try:
            rag_idx = DictionaryRAGIndex(st.session_state.data_dictionary)
            rag_idx.build_index(router)
            st.session_state.rag_index = rag_idx
        except Exception as e:
            return f"Error building RAG index: {str(e)}"
            
    matches = rag_idx.search(query, router, k=5)
    if not matches:
        return f"No matching columns found in dictionary for query '{query}'."
        
    result_str = "Matching columns found in the data dictionary:\n"
    for idx, (col, score) in enumerate(matches):
        result_str += (
            f"- Column: `{col.get('column_name', '')}` | Title: '{col.get('business_title', '')}' | "
            f"Type: {col.get('logical_type', '')} | PII: {col.get('is_pii', False)} ({col.get('pii_category') or 'N/A'}) | "
            f"Warning: {col.get('data_quality_warning') or 'None'} | Matching Confidence: {score:.2f}\n"
            f"  Description: {col.get('description', '')}\n"
        )
    return result_str

def tool_execute_pandas_query(code: str) -> str:
    """Executes a Pandas query on the loaded dataframe 'df'."""
    if st.session_state.df is None:
        return "Error: No dataset has been loaded in memory. Please upload a dataset in Tab 1."
    return execute_pandas_query(code, st.session_state.df)

def tool_get_dataset_schema() -> str:
    """Gets the dataset schema overview (columns, native types, null percentage, row count)."""
    if st.session_state.schema_digest:
        digest = st.session_state.schema_digest
    elif st.session_state.df is not None:
        try:
            digest = {
                "file_name": st.session_state.uploaded_file_name or "dataset",
                "total_rows": len(st.session_state.df),
                "total_columns": len(st.session_state.df.columns),
                "columns": [
                    {
                        "column_name": str(col),
                        "native_type": str(st.session_state.df[col].dtype),
                        "null_percentage": round((st.session_state.df[col].isnull().sum() / len(st.session_state.df)) * 100, 2),
                        "unique_count": int(st.session_state.df[col].nunique())
                    }
                    for col in st.session_state.df.columns
                ]
            }
        except Exception as e:
            return f"Error profiling schema: {str(e)}"
    else:
        return "Error: No dataset has been loaded."
        
    return json.dumps(digest, indent=2)

def tool_save_dataset_changes(dummy_input: str = "") -> str:
    """Saves the current DataFrame in memory back to the file on disk, making all changes permanent."""
    if st.session_state.df is None:
        return "Error: No active dataset loaded to save."
    filename = st.session_state.uploaded_file_name or "dataset.csv"
    try:
        # Write to disk
        if filename.lower().endswith('.csv'):
            st.session_state.df.to_csv(filename, index=False)
        elif filename.lower().endswith('.json'):
            st.session_state.df.to_json(filename, orient='records', indent=2)
        else:
            st.session_state.df.to_csv(filename, index=False)
            
        # Update cached bytes and profile digest
        buffer = io.BytesIO()
        if filename.lower().endswith('.csv'):
            st.session_state.df.to_csv(buffer, index=False)
        elif filename.lower().endswith('.json'):
            st.session_state.df.to_json(buffer, orient='records', indent=2)
        st.session_state.uploaded_file_bytes = buffer.getvalue()
        
        from profiler import profile_dataset
        st.session_state.schema_digest = profile_dataset(
            st.session_state.uploaded_file_bytes, filename
        )
        
        return f"Success: Modified dataset successfully saved back to original file '{filename}' on disk, and schema profiles have been updated."
    except Exception as e:
        return f"Error saving dataset changes to disk: {str(e)}"

def run_agentic_loop(user_query: str, chat_history: List[Dict[str, str]]) -> Tuple[str, List[Dict[str, Any]]]:
    steps = []
    
    # Format chat history for context
    history_str = ""
    for turn in chat_history[-6:]:
        role = "User" if turn['role'] == 'user' else "Assistant"
        history_str += f"{role}: {turn['content']}\n"
        
    # Standard tools overview
    tools_desc = (
        "You have access to the following tools to assist you:\n"
        "1. `search_dictionary`: Use this to search the data dictionary schema for specific columns, business titles, descriptions, PII flags, or warnings. Input: A natural language search query.\n"
        "2. `execute_pandas_query`: Use this to run python/pandas operations (counts, filters, calculations, averages) or render visualizations (graphs, charts) on the complete file dataframe. The dataframe is in memory as a local variable named 'df'. You can call Streamlit functions (like st.line_chart, st.bar_chart, st.scatter_chart) or generate matplotlib plots directly to draw graphs inside the interface. Input: A Python expression or code snippet.\n"
        "3. `get_dataset_schema`: Use this to retrieve the general structure of the dataset (row/column count, list of columns, native types, null percentage). Input: None (leave input empty).\n"
        "4. `save_dataset_changes`: Use this to save all in-memory changes or edits made to the DataFrame back to the original file on disk. Input: None (leave input empty).\n"
        "5. `respond`: Use this when you have collected enough information to compile the final conversational response to the user. Input: The complete final response string."
    )
    
    system_instruction = (
        "You are Lexi, the intelligent AI Agent for LexiData AI.\n"
        "Your goal is to answer the user's question by thinking step-by-step and executing actions using the tools provided.\n"
        "You MUST respond ONLY with a JSON object matching the AgentStep schema.\n"
        "Ensure you call the tools appropriately based on what is needed. If you need to write Pandas code, check columns in the dictionary first to avoid KeyError. If you get an execution error, read the observation and correct your code in the next step."
    )
    
    max_steps = 5
    
    for step_num in range(max_steps):
        steps_history_str = ""
        for idx, step in enumerate(steps):
            steps_history_str += (
                f"--- Step {idx+1} ---\n"
                f"Thought: {step['thought']}\n"
                f"Action: {step['action']}\n"
                f"Action Input: {step['action_input']}\n"
                f"Observation: {step['observation']}\n"
            )
            
        prompt = (
            f"=== USER CONVERSATION HISTORY ===\n{history_str}\n"
            f"=== USER QUESTION ===\n{user_query}\n\n"
            f"=== AVAILABLE TOOLS ===\n{tools_desc}\n\n"
            f"=== PREVIOUS AGENT STEPS IN THIS TURN ===\n{steps_history_str or 'No steps taken yet.'}\n\n"
            f"Provide your next step. If you have the answer, use the 'respond' action."
        )
        
        with st.spinner(f"🧠 Step {step_num+1}: Thinking..."):
            try:
                response_raw = router.generate_content(
                    prompt=prompt,
                    response_schema=AgentStep,
                    system_instruction=system_instruction
                )
                
                step_data = clean_and_parse_json(response_raw)
                thought = step_data.get("thought", "")
                action = step_data.get("action", "respond")
                action_input = step_data.get("action_input", "")
            except Exception as e:
                thought = f"Encountered error while processing step: {str(e)}"
                action = "respond"
                action_input = f"I apologize, but I encountered an error during my reasoning loop: {str(e)}"
                
        observation = ""
        if action == "respond":
            steps.append({
                "thought": thought,
                "action": action,
                "action_input": action_input,
                "observation": "Final response delivered to user."
            })
            return action_input, steps
            
        elif action == "search_dictionary":
            with st.spinner(f"🔍 Step {step_num+1}: Searching dictionary for '{action_input}'..."):
                observation = tool_search_dictionary(action_input)
                
        elif action == "execute_pandas_query":
            with st.spinner(f"💻 Step {step_num+1}: Running query `{action_input}`..."):
                observation = tool_execute_pandas_query(action_input)
                
        elif action == "get_dataset_schema":
            with st.spinner(f"📋 Step {step_num+1}: Loading schema overview..."):
                observation = tool_get_dataset_schema()
                
        elif action == "save_dataset_changes":
            with st.spinner(f"💾 Step {step_num+1}: Saving modifications to disk..."):
                observation = tool_save_dataset_changes()
                
        else:
            observation = f"Error: Unknown tool '{action}'."
            
        steps.append({
            "thought": thought,
            "action": action,
            "action_input": action_input,
            "observation": observation
        })
        
        # Render step results immediately in Streamlit status box
        with st.status(f"⚙️ Step {step_num+1}: {thought[:60]}...", expanded=False):
            st.markdown(f"**Thought:** {thought}")
            st.markdown(f"**Tool:** `{action}`")
            st.markdown(f"**Input:** `{action_input}`")
            st.markdown(f"**Observation:**")
            st.code(observation, language="text" if action != "execute_pandas_query" else "python")
            
    # Fallback response compilation
    fallback_prompt = (
        f"We hit the maximum number of reasoning steps ({max_steps}) for the query: '{user_query}'.\n"
        f"Here is what was tried:\n{json.dumps(steps, indent=2)}\n\n"
        f"Compile a direct response to the user explaining what you found or why you couldn't complete it."
    )
    
    with st.spinner("✍️ Compiling fallback response..."):
        fallback_response = router.generate_content(
            prompt=fallback_prompt,
            system_instruction="Explain clearly that you reached the reasoning limit but summarize your findings."
        )
        
    return fallback_response, steps

# --- SIDEBAR: Premium Connection & Guide Control Panel ---
st.sidebar.title("🔮 LexiData Control Panel")
st.sidebar.caption("Advanced AI Agent & Data Visualizer")

# --- Provider Toggle Control ---
st.sidebar.markdown("### ⚙️ LLM Provider Selection")

default_provider_index = 0 if router.provider == "gemini" else 1

provider_selection = st.sidebar.radio(
    "Select Model Source",
    ["Google Gemini (Cloud)", "Ollama (Local)"],
    index=default_provider_index,
    help="Toggle between cloud Gemini fallback endpoints and offline local models."
)

selected_provider = "gemini" if "Gemini" in provider_selection else "ollama"
router.set_provider(selected_provider)

has_keys = len(router.api_keys) > 0

# Dynamic connection status badge
status_html = ""
if selected_provider == "gemini":
    if has_keys:
        status_html = """
        <div class="sidebar-status-box" style="border-left: 4px solid #10b981; padding: 12px; background: rgba(16, 185, 129, 0.05);">
            <div style="display:flex; align-items:center; gap:8px;">
                <span style="display:inline-block; width:10px; height:10px; border-radius:50%; background:#10b981; box-shadow:0 0 8px #10b981;"></span>
                <strong style="color: #ffffff; font-size:0.95rem;">Gemini Online</strong>
            </div>
            <div style="font-size:0.8rem; color:#9ca3af; margin-top:6px;">
                Connected securely via <code>.env</code> configurations. Ready to process queries and compile dictionaries.
            </div>
        </div>
        """
    else:
        status_html = """
        <div class="sidebar-status-box" style="border-left: 4px solid #ef4444; padding: 12px; background: rgba(239, 68, 68, 0.05);">
            <div style="display:flex; align-items:center; gap:8px;">
                <span style="display:inline-block; width:10px; height:10px; border-radius:50%; background:#ef4444; box-shadow:0 0 8px #ef4444;"></span>
                <strong style="color: #ffffff; font-size:0.95rem;">Gemini Offline</strong>
            </div>
            <div style="font-size:0.8rem; color:#9ca3af; margin-top:6px;">
                No API Keys detected! Please define <code>GEMINI_API_KEYS</code> inside your <code>.env</code> file.
            </div>
        </div>
        """
else:
    ollama_connected = False
    ollama_model_name = router.ollama_model
    import requests
    try:
        # Ping local Ollama endpoint with short timeout
        response = requests.get(f"{router.ollama_url}/api/tags", timeout=1.5)
        if response.status_code == 200:
            ollama_connected = True
            try:
                models_list = [m["name"] for m in response.json().get("models", [])]
                found_model = False
                for m in models_list:
                    if ollama_model_name in m or m in ollama_model_name:
                        found_model = True
                        ollama_model_name = m # Use exact model name tag
                        break
                if not found_model and models_list:
                    ollama_model_name += " (Not Pulled)"
            except Exception:
                pass
    except Exception:
        ollama_connected = False

    if ollama_connected:
        status_html = f"""
        <div class="sidebar-status-box" style="border-left: 4px solid #10b981; padding: 12px; background: rgba(16, 185, 129, 0.05);">
            <div style="display:flex; align-items:center; gap:8px;">
                <span style="display:inline-block; width:10px; height:10px; border-radius:50%; background:#10b981; box-shadow:0 0 8px #10b981;"></span>
                <strong style="color: #ffffff; font-size:0.95rem;">Ollama Connected</strong>
            </div>
            <div style="font-size:0.8rem; color:#9ca3af; margin-top:6px;">
                Running locally on <code>{router.ollama_url}</code>.<br>
                <b>Model:</b> <code style="color:#a78bfa;">{ollama_model_name}</code>
            </div>
        </div>
        """
    else:
        status_html = f"""
        <div class="sidebar-status-box" style="border-left: 4px solid #ef4444; padding: 12px; background: rgba(239, 68, 68, 0.05);">
            <div style="display:flex; align-items:center; gap:8px;">
                <span style="display:inline-block; width:10px; height:10px; border-radius:50%; background:#ef4444; box-shadow:0 0 8px #ef4444;"></span>
                <strong style="color: #ffffff; font-size:0.95rem;">Ollama Offline</strong>
            </div>
            <div style="font-size:0.8rem; color:#9ca3af; margin-top:6px;">
                Unreachable at <code>{router.ollama_url}</code>. Make sure Ollama desktop app is open and running.
            </div>
        </div>
        """
st.sidebar.markdown(status_html, unsafe_allow_html=True)

# Active File Metadata Card
if st.session_state.df is not None:
    filename = st.session_state.uploaded_file_name or "Active Dataset"
    rows = len(st.session_state.df)
    cols = len(st.session_state.df.columns)
    
    st.sidebar.markdown("### 📊 Active File Details")
    metadata_html = f"""
    <div style="background: rgba(255,255,255,0.02); border: 1px solid rgba(255,255,255,0.06); border-radius: 12px; padding: 12px; box-shadow: inset 0 2px 4px rgba(0,0,0,0.2);">
        <div style="font-size:0.85rem; color:#9ca3af; margin-bottom: 4px;"><b>File:</b> <span style="color:#a78bfa; font-family:monospace;">{filename}</span></div>
        <div style="font-size:0.85rem; color:#9ca3af; margin-bottom: 4px;"><b>Total Rows:</b> <span style="color:#f3f4f6; font-weight:600;">{rows:,}</span></div>
        <div style="font-size:0.85rem; color:#9ca3af;"><b>Total Columns:</b> <span style="color:#f3f4f6; font-weight:600;">{cols}</span></div>
    </div>
    """
    st.sidebar.markdown(metadata_html, unsafe_allow_html=True)

# Interactive Agent Capabilities Guide
st.sidebar.markdown("### 🤖 What Lexi Can Do")
guide_html = """
<div style="font-size: 0.85rem; color: #d1d5db; line-height: 1.5; background: rgba(255,255,255,0.01); border: 1px solid rgba(255,255,255,0.04); border-radius: 12px; padding: 12px;">
    <ul style="padding-left: 18px; margin: 0;">
        <li style="margin-bottom: 8px;">📊 <b>Data Visualizations:</b> Ask Lexi to plot charts. E.g., <i>"Create a bar chart of spend by first name"</i>.</li>
        <li style="margin-bottom: 8px;">✍️ <b>File Editing:</b> Ask Lexi to modify values or drop columns. E.g., <i>"Capitalize first names and delete email nulls"</i>.</li>
        <li style="margin-bottom: 8px;">💾 <b>Save Changes:</b> Ask Lexi to save edits. E.g., <i>"Make these changes permanent in my original file"</i>.</li>
        <li>🔎 <b>Schema RAG Lookup:</b> Ask about column definitions or PII statuses.</li>
    </ul>
</div>
"""
st.sidebar.markdown(guide_html, unsafe_allow_html=True)

# --- MAIN APP LAYOUT ---
st.markdown('<h1>🔮 <span class="glow-text">LexiData AI</span></h1>', unsafe_allow_html=True)
st.markdown('<p style="font-size: 1.1rem; color: #9ca3af; margin-top: -10px; margin-bottom: 2rem;">Intelligent Dataset Profiler & Resilient Schema Enrichment Agent</p>', unsafe_allow_html=True)

# Create Multi-tab interface
tab_upload, tab_dictionary, tab_chat = st.tabs([
    "📥 Ingest & Profile", 
    "📋 AI Data Dictionary", 
    "💬 Lexi Chat Agent"
])

# ==================== TAB 1: DATA UPLOAD & INGEST ====================
with tab_upload:
    st.markdown("### 📊 Ingest Dataset")
    st.write("Upload a CSV or JSON dataset. LexiData AI will compile a token-efficient local profile to feed Gemini.")
    
    uploaded_file = st.file_uploader(
        "Choose CSV or JSON dataset",
        type=["csv", "json"],
        help="Upload CSV or JSON files for schema generation."
    )
    
    if uploaded_file is not None:
        file_bytes = uploaded_file.read()
        st.session_state.uploaded_file_bytes = file_bytes
        st.session_state.uploaded_file_name = uploaded_file.name
        
        # Cache full dataframe in memory for data querying
        try:
            if uploaded_file.name.lower().endswith('.csv'):
                st.session_state.df = pd.read_csv(io.BytesIO(file_bytes))
            elif uploaded_file.name.lower().endswith('.json'):
                st.session_state.df = pd.read_json(io.BytesIO(file_bytes))
        except Exception as e:
            st.error(f"Error loading full dataset: {str(e)}")
        
    if st.session_state.uploaded_file_bytes is not None:
        file_name = st.session_state.uploaded_file_name
        file_bytes = st.session_state.uploaded_file_bytes
        
        try:
            preview_df = get_df_preview(file_content=file_bytes, file_name=file_name)
            
            st.markdown("#### 🔍 Local Dataset Profile Preview")
            
            cols_stat = st.columns(3)
            with cols_stat[0]:
                st.markdown(f'<div class="stat-box"><div class="stat-val">{file_name}</div><div class="stat-label">File Name</div></div>', unsafe_allow_html=True)
            with cols_stat[1]:
                if st.session_state.schema_digest is None or st.session_state.schema_digest.get("file_name") != file_name:
                    with st.spinner("Generating local statistics..."):
                        st.session_state.schema_digest = profile_dataset(file_bytes, file_name)
                
                rows_count = st.session_state.schema_digest["total_rows"]
                st.markdown(f'<div class="stat-box"><div class="stat-val">{rows_count:,}</div><div class="stat-label">Total Rows</div></div>', unsafe_allow_html=True)
            with cols_stat[2]:
                cols_count = st.session_state.schema_digest["total_columns"]
                st.markdown(f'<div class="stat-box"><div class="stat-val">{cols_count}</div><div class="stat-label">Total Columns</div></div>', unsafe_allow_html=True)
                
            st.write("")
            if st.session_state.df is not None:
                st.dataframe(st.session_state.df, width='stretch', height=400)
            else:
                st.dataframe(preview_df, width='stretch', height=400)
            
            st.write("")
            st.markdown("---")
            st.markdown("#### ✨ Enrich Schema with Gemini AI")
            st.write("Generate high-quality business names, Descriptions, PII markers, logical types, and data quality alerts using primary and fallback Gemini APIs.")
            
            if not has_keys:
                st.warning("⚠️ Please define your GEMINI_API_KEYS environment variable inside the `.env` file to unlock agent capabilities.")
            else:
                if st.button("🚀 Compile AI Data Dictionary", type="primary", width='stretch'):
                    try:
                        st.session_state.data_dictionary = None
                        st.session_state.rag_index = None
                        st.session_state.chat_history = []
                        
                        digest = st.session_state.schema_digest
                        digest_str = json.dumps(digest, indent=2)
                        
                        prompt = (
                            f"Generate a comprehensive data dictionary for the following 'Schema Digest' dataset profile:\n\n"
                            f"```json\n{digest_str}\n```\n\n"
                            f"Make sure to follow the structured schema exactly:\n"
                            f"- column_name: matches the exact column name in the profile.\n"
                            f"- business_title: clear, professional, Title-Cased name.\n"
                            f"- description: exactly one sentence explaining what this data field represents business-wise.\n"
                            f"- logical_type: one of [Primary Key, Foreign Key, Temporal, Status Code, Categorical, Numeric, Text, Identifier].\n"
                            f"- is_pii: true if column contains sensitive personal data, else false.\n"
                            f"- pii_category: category name if is_pii is true, else null.\n"
                            f"- data_quality_warning: warning if null percentage is high (>10%) or sample values indicate corruption, else null."
                        )
                        
                        system_instruction = (
                            "You are an expert enterprise data governance agent. Your output must be strict JSON matching the provided schema, representing the enriched dictionary."
                        )
                        
                        with st.spinner("🧠 Querying Gemini model... Running fallback routing if quotas are exceeded..."):
                            raw_response = router.generate_content(
                                prompt=prompt,
                                response_schema=DataDictionarySchema,
                                system_instruction=system_instruction
                            )
                            
                            parsed_data = clean_and_parse_json(raw_response)
                            st.session_state.data_dictionary = parsed_data.get("columns", [])
                            
                            with st.spinner("🧭 Creating RAG index vector embeddings for chat..."):
                                rag_idx = DictionaryRAGIndex(st.session_state.data_dictionary)
                                rag_idx.build_index(router)
                                st.session_state.rag_index = rag_idx
                                
                            st.success("🎉 Data Dictionary enriched successfully! Visit Tab 2 and Tab 3 to explore.")
                            st.toast("Data Dictionary Ready!", icon="✅")
                            
                    except Exception as e:
                        st.error(f"❌ Generation failed: {str(e)}")
                        st.exception(e)
        except Exception as e:
            st.error(f"Error loading preview: {str(e)}")
    else:
        st.markdown(
            """
            <div class="glass-card" style="text-align: center; padding: 3rem 1.5rem;">
                <h3 style="color:#a78bfa; margin-bottom:10px;">No Dataset Loaded</h3>
                <p style="color:#9ca3af; max-width: 500px; margin: 0 auto 20px;">
                    Get started by uploading a CSV or JSON file above. LexiData AI will profile it instantly and compile the dictionary using highly robust model-fallback paths.
                </p>
                <div style="font-size: 0.8rem; color: #6b7280; font-family: monospace;">
                    Supports CSV format & JSON profiles.
                </div>
            </div>
            """, 
            unsafe_allow_html=True
        )

# ==================== TAB 2: AI DATA DICTIONARY ====================
with tab_dictionary:
    st.markdown("### 📋 AI Enriched Data Dictionary")
    
    if st.session_state.data_dictionary is None:
        st.info("💡 Please upload a dataset in Tab 1 and click 'Compile AI Data Dictionary' to generate this catalog.")
    else:
        st.write("You can review the enriched data dictionary below. Use the interactive editor for human-in-the-loop updates, or browse the stunning visual catalog gallery.")
        
        df_dict = pd.DataFrame(st.session_state.data_dictionary)
        
        edited_df = st.data_editor(
            df_dict,
            column_config={
                "column_name": st.column_config.TextColumn("Column Name", disabled=True),
                "business_title": st.column_config.TextColumn("Business Title"),
                "description": st.column_config.TextColumn("Description"),
                "logical_type": st.column_config.SelectboxColumn("Logical Type", options=["Primary Key", "Foreign Key", "Temporal", "Status Code", "Categorical", "Numeric", "Text", "Identifier"]),
                "is_pii": st.column_config.CheckboxColumn("Is PII?"),
                "pii_category": st.column_config.TextColumn("PII Category"),
                "data_quality_warning": st.column_config.TextColumn("Data Quality Warning")
            },
            width='stretch',
            num_rows="fixed"
        )
        
        if not edited_df.equals(df_dict):
            new_dictionary = edited_df.to_dict(orient="records")
            for col in new_dictionary:
                for key, val in col.items():
                    if pd.isna(val):
                        col[key] = None
                        
            st.session_state.data_dictionary = new_dictionary
            
            if st.session_state.rag_index is not None:
                st.session_state.rag_index.data_dictionary = new_dictionary
                
            st.toast("✍️ Dictionary overrides saved successfully!", icon="💾")
            
        st.write("")
        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            csv_data = edited_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                "📥 Download Dictionary as CSV",
                data=csv_data,
                file_name=f"lexidata_dictionary_{st.session_state.uploaded_file_name or 'dataset'}.csv",
                mime="text/csv",
                width='stretch'
            )
        with col_dl2:
            json_data = json.dumps(st.session_state.data_dictionary, indent=2).encode('utf-8')
            st.download_button(
                "📥 Download Dictionary as JSON",
                data=json_data,
                file_name=f"lexidata_dictionary_{st.session_state.uploaded_file_name or 'dataset'}.json",
                mime="application/json",
                width='stretch'
            )
            
        st.write("")
        st.markdown("---")
        st.markdown("#### 🎨 Visual Schema Card Gallery")
        
        col_grid = st.columns(2)
        for idx, col_data in enumerate(st.session_state.data_dictionary):
            target_col = col_grid[idx % 2]
            
            col_name = col_data.get("column_name", "")
            bus_title = col_data.get("business_title", "")
            desc = col_data.get("description", "")
            l_type = col_data.get("logical_type", "Standard")
            is_pii = col_data.get("is_pii", False)
            pii_cat = col_data.get("pii_category", None)
            dq_warn = col_data.get("data_quality_warning", None)
            
            badges_html = f'<span class="badge badge-type">{l_type}</span>'
            if is_pii:
                badges_html += f'<span class="badge badge-pii">🛡️ PII: {pii_cat or "Identity"}</span>'
            if dq_warn:
                badges_html += f'<span class="badge badge-warning">⚠️ Warning: {dq_warn}</span>'
                
            card_html = f"""
            <div class="glass-card">
                <div style="display:flex; justify-content:space-between; align-items:flex-start; margin-bottom:10px;">
                    <div>
                        <span style="font-family:monospace; color:#818cf8; font-size:0.9rem;">{col_name}</span>
                        <h4 style="margin: 2px 0 0 0; color:#f3f4f6;">{bus_title}</h4>
                    </div>
                </div>
                <div style="margin-bottom: 12px;">{badges_html}</div>
                <p style="color:#d1d5db; font-size:0.92rem; margin:0; line-height:1.4;">{desc}</p>
            </div>
            """
            target_col.markdown(card_html, unsafe_allow_html=True)

# ==================== TAB 3: LEXI CHAT AGENT ====================
with tab_chat:
    st.markdown("### 💬 Talk to your Data Dictionary & Complete Dataset")
    st.write("Ask natural language questions about your **schema dictionary** (columns, PII, warnings) OR **actual dataset rows** (averages, maximum values, lookups). LexiData AI evaluates queries locally on the complete file using fuzzy logic typo matching!")
    
    if st.session_state.data_dictionary is None:
        st.info("💡 Please upload a dataset in Tab 1 and generate the AI Data Dictionary to unlock the Chat Agent.")
    else:
        # Predefined prompt pills (updated to showcase full dataset checks!)
        st.markdown("🤖 **Suggested Questions:**")
        pills = [
            "Who has the highest monthly spend?",
            "How many active status rows are in the file?",
            "Where is user contact info stored?",
            "What is the average monthly spend?",
        ]
        
        cols_pills = st.columns(4)
        selected_pill = None
        for i, pill in enumerate(pills):
            if cols_pills[i].button(pill, key=f"pill_{i}", width='stretch'):
                selected_pill = pill
                
        st.write("")
        chat_container = st.container()
        
        with chat_container:
            for msg in st.session_state.chat_history:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])
                    
                    # If this message was executed using the agentic loop, show steps
                    if "steps" in msg:
                        with st.expander("🧠 View Agent Reasoning & Actions", expanded=False):
                            for idx, step in enumerate(msg["steps"]):
                                st.markdown(f"**Step {idx+1}:**")
                                st.markdown(f"*Thought:* {step['thought']}")
                                st.markdown(f"*Action ({step['action']}):* `{step['action_input']}`")
                                if step['action'] != 'respond':
                                    st.markdown(f"*Observation:*")
                                    st.code(step["observation"], language="text" if step["action"] != "execute_pandas_query" else "python")
                                st.markdown("---")
                    
                    # Fallback backward compatibility for old session data
                    elif "pandas_code" in msg:
                        with st.expander("💻 Code Execution Sandbox Logs", expanded=False):
                            st.markdown("**Generated Pandas Expression:**")
                            st.code(msg["pandas_code"], language="python")
                            st.markdown("**Complete File Execution Result:**")
                            st.code(msg["exec_result"], language="text")
                            
                    if "matched_cols" in msg and "steps" not in msg:
                        with st.expander("📍 Retrieved Column Context (RAG matches)", expanded=False):
                            for col in msg["matched_cols"]:
                                st.markdown(f"- `{col['column_name']}` ({col['business_title']}) — *{col['logical_type']}*")
                                
        user_query = st.chat_input("Ask a question about the schema or complete file...")
        
        if selected_pill:
            user_query = selected_pill
            
        if user_query:
            with st.chat_message("user"):
                st.markdown(user_query)
            st.session_state.chat_history.append({"role": "user", "content": user_query})
            
            with st.chat_message("assistant"):
                message_placeholder = st.empty()
                
                try:
                    final_response, agent_steps = run_agentic_loop(
                        user_query=user_query,
                        chat_history=st.session_state.chat_history[:-1]
                    )
                    
                    message_placeholder.markdown(final_response)
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": final_response,
                        "steps": agent_steps
                    })
                            
                except Exception as e:
                    st.error(f"❌ Chat Query failed: {str(e)}")
                    st.exception(e)
                    
            st.rerun()
