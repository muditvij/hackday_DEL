import streamlit as st
import os
import io
import json
import pandas as pd
from pydantic import BaseModel, Field
from typing import List, Optional

# Import backend modules
from router import GeminiRouter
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

/* Custom Gradient Header Text */
.glow-text {
    background: linear-gradient(135deg, #a5b4fc 0%, #c084fc 50%, #818cf8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 800;
}

/* Glassmorphic Container Cards */
.glass-card {
    background: rgba(22, 28, 45, 0.4);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 1.2rem;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.25);
    transition: transform 0.2s ease, border-color 0.2s ease;
}
.glass-card:hover {
    transform: translateY(-2px);
    border-color: rgba(139, 92, 246, 0.3);
}

/* Glowing Badges */
.badge {
    display: inline-block;
    padding: 3px 8px;
    border-radius: 6px;
    font-size: 0.75rem;
    font-weight: 600;
    margin-right: 6px;
    margin-bottom: 6px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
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

/* Sidebar Dashboard status styles */
.sidebar-status-box {
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.05);
    border-radius: 8px;
    padding: 10px;
    margin-bottom: 12px;
}
.pulse-green {
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: #10b981;
    box-shadow: 0 0 8px #10b981;
}
.pulse-amber {
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: #f59e0b;
    box-shadow: 0 0 8px #f59e0b;
}

/* Sub-card statistics layout */
.stat-box {
    text-align: center;
    padding: 10px;
    background: rgba(255, 255, 255, 0.02);
    border-radius: 6px;
    border: 1px solid rgba(255, 255, 255, 0.04);
}
.stat-val {
    font-size: 1.5rem;
    font-weight: 700;
    color: #a78bfa;
}
.stat-label {
    font-size: 0.75rem;
    color: #9ca3af;
    text-transform: uppercase;
}
</style>
""", unsafe_allow_html=True)

# --- Session State Initialization ---
def _parse_api_key_string(raw_keys: str) -> List[str]:
    if not raw_keys:
        return []

    normalized_keys = raw_keys.replace("\n", ",").replace(";", ",")
    return [key.strip() for key in normalized_keys.split(",") if key.strip()]


def _load_initial_api_key_string() -> str:
    for env_name in ("GEMINI_API_KEYS", "GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_GEMINI_API_KEY"):
        env_value = os.environ.get(env_name, "").strip()
        if env_value:
            return env_value
    return ""


if 'api_keys_str' not in st.session_state:
    st.session_state.api_keys_str = _load_initial_api_key_string()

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
    keys_list = _parse_api_key_string(st.session_state.api_keys_str)
    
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

# --- SIDEBAR: API Status Dashboard ---
st.sidebar.title("🔮 LexiData Dashboard")
st.sidebar.caption("Intelligent Schema Enrichment & Fallback Broker")

# Comma-separated API Keys inputs
input_keys = st.sidebar.text_input(
    "🔑 Google API Key(s)",
    value=st.session_state.api_keys_str,
    help="Enter one API key, or multiple fallback keys separated by commas, semicolons, or newlines.",
    placeholder="Paste your Gemini API key here",
    type="password"
)

if input_keys != st.session_state.api_keys_str:
    st.session_state.api_keys_str = input_keys
    router.update_keys(_parse_api_key_string(input_keys))
    st.sidebar.success("🔑 API Keys updated!")

# Active Router Status Display
active_model = router.get_active_model()
active_key_idx = router.current_key_idx
has_keys = len(router.api_keys) > 0

st.sidebar.markdown("### 📡 API Status Monitor")
status_html = ""
if not has_keys:
    status_html = '<div class="sidebar-status-box" style="border-left: 3px solid #ef4444;"><span style="color: #f87171; font-weight:600;">🔴 No API Key Loaded</span><br><small style="color:#9ca3af;">Insert key(s) to activate agent.</small></div>'
else:
    fallback_occurred = any(log.get("is_warning") for log in st.session_state.fallback_logs)
    badge_class = "pulse-amber" if fallback_occurred else "pulse-green"
    pulse_text = "Fallback Active" if fallback_occurred else "All Systems Operational"
    status_html = f"""
    <div class="sidebar-status-box" style="border-left: 3px solid {'#f59e0b' if fallback_occurred else '#10b981'};">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom: 4px;">
            <strong style="color: #f3f4f6;">{pulse_text}</strong>
            <span class="{badge_class}"></span>
        </div>
        <div style="font-size:0.85rem; color:#9ca3af; margin-top:2px;">
            <b>Active Model:</b> <code style="color:#a78bfa;">{active_model}</code><br>
            <b>Active Key Slot:</b> Key {active_key_idx + 1} / {len(router.api_keys)}
        </div>
    </div>
    """
st.sidebar.markdown(status_html, unsafe_allow_html=True)

# Quota Fallback Simulation Widget
st.sidebar.markdown("### 🧪 Quota Fallback Simulation")
sim_on = st.sidebar.checkbox(
    "Simulate '429 Quota Exceeded'",
    value=False,
    help="Force the next API call to return a simulated 429 error and trigger active key or model rotation immediately."
)
if sim_on:
    router.simulate_429 = True
else:
    router.simulate_429 = False

# Sidebar Fallback logs
st.sidebar.markdown("### 📜 Real-time Router Logs")
with st.sidebar.expander("Show Activity Feed", expanded=False):
    if not st.session_state.fallback_logs:
        st.caption("No operations logged yet.")
    else:
        for log in reversed(st.session_state.fallback_logs):
            time_str = log["time"]
            msg = log["msg"]
            is_warn = log["is_warning"]
            color = "#f59e0b" if is_warn else "#10b981"
            st.markdown(f'<div style="font-size: 0.75rem; border-bottom: 1px solid rgba(255,255,255,0.05); padding: 4px 0;"><span style="color:{color}; font-weight:600;">[{time_str}]</span> {msg}</div>', unsafe_allow_html=True)

if st.sidebar.button("🧹 Clear Logs", use_container_width=True):
    st.session_state.fallback_logs = []
    st.rerun()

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
            st.dataframe(preview_df, use_container_width=True)
            
            st.write("")
            st.markdown("---")
            st.markdown("#### ✨ Enrich Schema with Gemini AI")
            st.write("Generate high-quality business names, Descriptions, PII markers, logical types, and data quality alerts using primary and fallback Gemini APIs.")
            
            if not has_keys:
                st.warning("⚠️ Please provide a Google API Key in the sidebar before generating the schema.")
            else:
                if st.button("🚀 Compile AI Data Dictionary", type="primary", use_container_width=True):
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
                            
                            parsed_data = json.loads(raw_response)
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
            use_container_width=True,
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
                use_container_width=True
            )
        with col_dl2:
            json_data = json.dumps(st.session_state.data_dictionary, indent=2).encode('utf-8')
            st.download_button(
                "📥 Download Dictionary as JSON",
                data=json_data,
                file_name=f"lexidata_dictionary_{st.session_state.uploaded_file_name or 'dataset'}.json",
                mime="application/json",
                use_container_width=True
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
            if cols_pills[i].button(pill, key=f"pill_{i}", use_container_width=True):
                selected_pill = pill
                
        st.write("")
        chat_container = st.container()
        
        with chat_container:
            for msg in st.session_state.chat_history:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])
                    
                    # If this message was a Pandas data query, display code + raw logs in expander
                    if "pandas_code" in msg:
                        with st.expander("💻 Code Execution Sandbox Logs", expanded=False):
                            st.markdown("**Generated Pandas Expression:**")
                            st.code(msg["pandas_code"], language="python")
                            st.markdown("**Complete File Execution Result:**")
                            st.code(msg["exec_result"], language="text")
                            
                    if "matched_cols" in msg and not msg.get("pandas_code"):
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
                    with st.spinner("💭 Searching dictionary & evaluating reasoning..."):
                        rag_idx = st.session_state.rag_index
                        if rag_idx is None:
                            rag_idx = DictionaryRAGIndex(st.session_state.data_dictionary)
                            rag_idx.build_index(router)
                            st.session_state.rag_index = rag_idx
                            
                        # Search RAG columns using our advanced Vector + Fuzzy algorithm!
                        matches = rag_idx.search(user_query, router, k=5)
                        matched_cols = [item[0] for item in matches]
                        
                        # Format matched columns for Gemini reasoning
                        context_str = ""
                        for idx, col in enumerate(matched_cols):
                            context_str += (
                                f"- Column: `{col['column_name']}` | Title: '{col['business_title']}' | Logical Type: {col['logical_type']} | PII: {col['is_pii']} | Warnings: {col['data_quality_warning'] or 'None'}\n"
                            )
                            
                        history_str = ""
                        for turn in st.session_state.chat_history[:-1][-6:]:
                            role = "User" if turn['role'] == 'user' else "Assistant"
                            history_str += f"{role}: {turn['content']}\n"
                            
                        system_prompt = (
                            "You are Lexi, the Advanced Data Dictionary and Data Query Agent.\n"
                            "Your job is to decide whether answering the user's question requires querying actual data row values (like averages, counts, calculations, lookups of specific cell records) or if it's a general schema question.\n\n"
                            "You must output a JSON structure matching the AgentDecision schema:\n"
                            "1. Set is_data_query to True if answering requires looking up, filtering, or summarizing row-level values in the DataFrame 'df'. Generate the Python Pandas code in 'pandas_code' (e.g. `df.loc[df['monthly_spend'].idxmax()]` or `df['account_status'].value_counts()`). The DataFrame variable is always named 'df'. Write a brief explanation in 'direct_response'.\n"
                            "2. Set is_data_query to False if the question only relates to schema names, definitions, columns, or types. Provide the final response directly in 'direct_response'.\n\n"
                            f"=== Schema Context (Matching columns) ===\n{context_str}"
                        )
                        
                        prompt = (
                            f"=== CONVERSATION HISTORY ===\n{history_str}\n"
                            f"User Question: {user_query}\n"
                            f"Provide your structured decision below:"
                        )
                        
                        # Call router
                        decision_raw = router.generate_content(
                            prompt=prompt,
                            response_schema=AgentDecision,
                            system_instruction=system_prompt
                        )
                        
                        decision = json.loads(decision_raw)
                        
                        is_data_query = decision.get("is_data_query", False)
                        pandas_code = decision.get("pandas_code")
                        direct_response = decision.get("direct_response", "")
                        
                        if is_data_query and pandas_code:
                            if st.session_state.df is None:
                                err_msg = "You asked a data-level question, but no active dataset is currently loaded in memory! Please upload a dataset in Tab 1 to enable data querying."
                                message_placeholder.markdown(err_msg)
                                st.session_state.chat_history.append({"role": "assistant", "content": err_msg})
                            else:
                                # We must execute the query locally on complete file!
                                st.write("💻 *Generated Pandas Query:*")
                                st.code(pandas_code, language="python")
                                
                                with st.spinner("⚡ Checking the complete file in memory..."):
                                    exec_result = execute_pandas_query(pandas_code, st.session_state.df)
                                    
                                st.write("📝 *Execution Output:*")
                                st.code(exec_result, language="text")
                                
                                # Call Gemini to synthesize a beautiful response
                                summary_prompt = (
                                    f"You are Lexi, the Advanced Data Dictionary and Data Query Agent.\n"
                                    f"The user asked: '{user_query}'\n"
                                    f"We ran the following Pandas code locally on the complete file: `{pandas_code}`\n"
                                    f"The execution returned the following result:\n"
                                    f"```\n{exec_result}\n```\n\n"
                                    f"Synthesize a beautiful, conversational, and precise answer for the user based strictly on these execution results."
                                )
                                
                                with st.spinner("✍️ Compiling final natural language response..."):
                                    final_text = router.generate_content(
                                        prompt=summary_prompt,
                                        system_instruction="Present the query execution results in a clean, user-friendly, and professional tone. Highlight figures, values, or records returned."
                                    )
                                    
                                message_placeholder.markdown(final_text)
                                
                                st.session_state.chat_history.append({
                                    "role": "assistant",
                                    "content": final_text,
                                    "matched_cols": matched_cols,
                                    "pandas_code": pandas_code,
                                    "exec_result": exec_result
                                })
                        else:
                            # Direct schema/meta answer
                            message_placeholder.markdown(direct_response)
                            st.session_state.chat_history.append({
                                "role": "assistant",
                                "content": direct_response,
                                "matched_cols": matched_cols
                            })
                            
                except Exception as e:
                    st.error(f"❌ Chat Query failed: {str(e)}")
                    st.exception(e)
                    
            st.rerun()
