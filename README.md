# 🔮 LexiData AI — Intelligent Data Dictionary Agent

LexiData AI is an enterprise-grade schema profiling, metadata enrichment, and natural language database catalog agent. It is designed to be highly resilient, supporting **Google Gemini (Cloud)** with automatic key rotation and model fallbacks, as well as **Ollama (Local)** for offline, secure data profiling.

---

## 🚀 Quick Start Setup (Fresh Windows PC)

Follow these steps to get LexiData AI up and running from scratch.

### 1. Install System Prerequisites
* **Python**: Download and install Python (3.11+) from [python.org/downloads](https://www.python.org/downloads/).
  > [!IMPORTANT]
  > Ensure you check the box for **"Add python.exe to PATH"** during installation.
* **Ollama (Optional - For Local Run)**: Download and install Ollama from [ollama.com](https://ollama.com).

### 2. Prepare Project Directory & Environment
Open your command prompt in the project root (`My-project\hackday_del`) and execute:
```cmd
# Create virtual environment
python -m venv venv

# Activate environment (Command Prompt)
venv\Scripts\activate

# Install required packages
python -m pip install -r requirements.txt
```

### 3. Configure Environment Variables (`.env`)
Create or edit `.env` in the project root:
```env
# --- Google Gemini Configuration ---
# Provide one or more keys (comma-separated) for automatic key-rotation
GEMINI_API_KEYS=your_primary_key,your_backup_key
# Fallback models priority
GEMINI_MODELS=gemini-2.5-flash,gemini-2.5-pro,gemini-2.0-flash,gemini-1.5-flash

# --- LLM Provider Selection ---
# Set to 'gemini' or 'ollama'
LLM_PROVIDER=gemini

# --- Local Ollama Configuration ---
OLLAMA_MODEL=phi4-mini
OLLAMA_URL=http://localhost:11434
```

---

## ⚙️ Model Setup Guides

### ☁️ Mode A: Google Gemini (Cloud)
To run in cloud mode, verify `LLM_PROVIDER=gemini` is configured in your `.env`. 
- **API Keys**: Get API keys from [Google AI Studio](https://aistudio.google.com/).
- **Resilient Fallback**: If a key hits a rate limit (429) or validation issues (400/403), the router automatically rotates through the list of keys, and subsequently falls back to backup models (e.g., flash to pro, or newer to older versions) to ensure uninterrupted service.

### 💻 Mode B: Ollama (Local & Offline)
To run in local mode, configure `LLM_PROVIDER=ollama` in your `.env`.
1. **Start Ollama Server**: Make sure the Ollama desktop app is open, or run:
   ```cmd
   ollama serve
   ```
2. **Pull the Model**: Pull the model specified in your `.env` (e.g. `phi4-mini`):
   ```cmd
   ollama pull phi4-mini
   ```
3. **Structured Outputs**: The router enforces structural output requirements natively. The local model's output is automatically cleaned, validated, and normalized to ensure a crash-free experience.

---

## 🎮 Launching the Application

Start the interactive Streamlit dashboard using:
```cmd
python -m streamlit run app.py
```
This will automatically open your default browser to **`http://localhost:8501`**.

### 🧪 Running Automated Tests
Run unit tests to verify fallback brokers and the local data querying engine:
```cmd
# Test router key rotation & exhaustion
python test_router.py

# Test pandas sandbox query executor
python test_executor.py
```

---

## 🔮 Architecture Overview

* **`app.py`**: Streamlit glassmorphic frontend including custom visual metadata card galleries and conversational UI.
* **`router.py`**: Dynamic fallback router supporting multi-key rotation, exponential backoffs, and strict JSON format extraction/normalization.
* **`profiler.py`**: Locally parses uploaded datasets to generate privacy-compliant schema digests (native types, null percentage, unique items).
* **`rag.py`**: Local hybrid index combining vector semantic similarity (Cosine) and difflib fuzzy matching for typo-tolerant searches.
* **`executor.py`**: Local sandbox environment for safe Pandas query evaluation.
