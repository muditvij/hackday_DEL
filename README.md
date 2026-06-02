# 🔮 LexiData AI — Intelligent Data Dictionary Agent

LexiData AI is an enterprise-grade schema profiling, metadata enrichment, and natural language database catalog agent. It is designed to be highly resilient against restrictive free-tier API quotas using a fallback key-rotation and model-switching architecture.

This guide is written specifically for users starting with a **completely fresh Windows PC** (with no Python, Git, or specialized tools installed). Below is every single command, step, and mouse-click required to get the application up and running from absolute scratch.

---

## 🛠️ Complete Scratch-to-Success Setup Guide (For Windows Users)

Follow these steps in order to install, set up, and run LexiData AI on your PC.

### 📥 Step 1: Install Python
Python is the programming language that runs LexiData AI.

1. **Download the Installer:**
   - Open your web browser (Microsoft Edge, Google Chrome, etc.) and go to the official Python download page: [python.org/downloads](https://www.python.org/downloads/).
   - Click the yellow **Download Python** (e.g. Python 3.11.x, 3.12.x, or newer) button to download the Windows installer.
2. **Run the Installer with Critical Settings:**
   - Locate and double-click the downloaded `.exe` file in your Downloads folder to start the installation.
   - ⚠️ **CRITICAL STEP (Do not skip!):** At the very bottom of the installer window, look for the checkbox that says:
     `[x] Add python.exe to PATH`
     Make sure this checkbox is **checked**! *(If you miss this, Windows won't know what "python" means when you try to type it in the terminal!)*
   - Click **Install Now** and wait for the installer to finish.
3. **Verify the Installation:**
   - Press the **Windows Key** on your keyboard, type **Command Prompt** (or `cmd`), and press **Enter**.
   - In the dark window that appears, type the following command exactly and press **Enter**:
     ```cmd
     python --version
     ```
     You should see `Python 3.12.x` (or your installed version) printed on screen.
   - Type this command to check that Python's package manager (`pip`) is installed:
     ```cmd
     pip --version
     ```
     If both commands print their versions successfully, Python is successfully installed!

---

### 📂 Step 2: Open the Command Prompt in Your Project Folder
Your project files are located at:
`C:\Users\win 10\Desktop\My-project\hackday_del`

Here is the easiest, most bulletproof Windows trick to open your terminal directly in this folder:
1. Open Windows **File Explorer** and go to your folder: `C:\Users\win 10\Desktop\My-project\hackday_del`.
2. Click on the **Address Bar** at the top of the File Explorer window (where the folder path is written).
3. Type `cmd` and press **Enter**.
4. A Command Prompt window will instantly open, already pointing directly to your project directory! You will see:
   `C:\Users\win 10\Desktop\My-project\hackday_del>`

*Alternative Method:* Open a fresh Command Prompt and type the following navigation command (include the double quotes since "win 10" has a space):
```cmd
cd "C:\Users\win 10\Desktop\My-project\hackday_del"
```

---

### 📦 Step 3: Create & Activate a Python Virtual Environment
A virtual environment isolates your project packages so they do not interfere with other apps on your computer.

1. **Create the Environment:**
   In your opened Command Prompt terminal, type the following and press **Enter**:
   ```cmd
   python -m venv venv
   ```
   *(This will create a new folder named `venv` inside your project directory containing a clean, private copy of Python).*

2. **Activate the Environment:**
   Depending on whether you are using **Command Prompt** or **PowerShell**, run the appropriate command:
   
   * **If you are using Command Prompt (Default & Recommended):**
     ```cmd
     venv\Scripts\activate
     ```
   * **If you are using PowerShell:**
     ```powershell
     .\venv\Scripts\Activate.ps1
     ```
     *Note for PowerShell users:* If you get a permission error saying *"execution of scripts is disabled on this system"*, run this command first to bypass it:
     ```powershell
     Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
     ```
     Then try activating the script again.

   **How to know it worked?** You will see `(venv)` prepended at the start of your terminal line, like this:
   `(venv) C:\Users\win 10\Desktop\My-project\hackday_del>`

---

### 📚 Step 4: Install Project Dependencies
With your virtual environment active, run this single command to automatically download and install all necessary packages:
```cmd
python -m pip install -r requirements.txt
```
This will automatically install the following:
* `google-genai` (Official next-gen Google AI SDK for Gemini models)
* `streamlit` (Premium web interface and dashboard framework)
* `pandas` (Advanced local data loading and profiling framework)
* `numpy` (High-speed vector operations for cosine similarity search)
* `pydantic` (Strict schema and structured API responses validator)

Wait a few moments for all packages to finish downloading and installing.

---

### 🔑 Step 5: Get a Google Gemini API Key
To enrich your database schema and chat with your datasets, you will need a Gemini API Key.
1. Open your browser and go to [Google AI Studio](https://aistudio.google.com/).
2. Log in with your standard Google (Gmail) account.
3. Click the blue **Create API Key** button.
4. Copy the generated key and keep it private.
5. You can enter this key directly into the **LexiData Dashboard** sidebar once the app loads, OR you can set it globally in your terminal before running. The app accepts a single key or multiple fallback keys separated by commas, semicolons, or newlines.
   * **For Command Prompt (cmd):**
     ```cmd
     set GEMINI_API_KEYS=your_api_key_here
     ```
   * **For PowerShell:**
     ```powershell
     $env:GEMINI_API_KEYS="your_api_key_here"
     ```
    * **Also supported:** `GEMINI_API_KEY`, `GOOGLE_API_KEY`, and `GOOGLE_GEMINI_API_KEY`.

---

### 🚀 Step 6: Start the LexiData AI Web App
Now you are ready to launch the app!
Because standard script directories are sometimes not registered globally in Windows paths, **always launch Streamlit using Python's module launcher (`python -m`)**:

```cmd
python -m streamlit run app.py
```

**What happens next:**
1. A local development web server will start in the background.
2. The terminal will print two web addresses:
   * Local URL: `http://localhost:8501`
   * Network URL: `http://192.168.x.x:8501`
3. Your default web browser will automatically pop open to **`http://localhost:8501`** showcasing the LexiData AI application interface!

---

### 🧪 Step 7: Running Automated Unit Tests
To verify the failsafe router logic offline, open a new active terminal in the project directory and execute the test script:
```cmd
python test_router.py
```
This executes emoji-safe console tests and prints a report proving endpoint rotators and exhaustion safeguards are functioning perfectly.

---

## 🔮 Core Architecture & Components

The codebase is completely modular, separating backend logical brokers from the interactive presentation layer:

1. **`app.py` (Streamlit Frontend)**: 
   - A highly-stylized dark mode UI with modern typography and fluid glassmorphic cards.
   - Integrates an interactive data grid editor (allowing human-in-the-loop schema overrides) alongside a responsive grid visual gallery.
   - Features a live **API Status Monitor** in the sidebar showcasing currently active models, rotated key counts, and direct logging feeds.

2. **`router.py` (Resilient Fallback Broker)**:
   - Evaluates a prioritized list of models: `gemini-3.5-flash` (Primary), `gemini-1.5-flash` (First backup), `gemini-2.0-flash` (Second backup), and `gemini-1.5-pro` (Final option).
   - Resolves transient `429` Rate Limits (RPM spikes) via automatic exponential backoff delays (`1s`, `2s`, `4s`).
   - Resolves daily quota blocks (RPD limits) by programmatically rotating across a comma-separated array of API Keys before falling back to backup models.

3. **`profiler.py` (Pandas Statistical Profiler)**:
   - Performs rapid local calculations on CSV and JSON datasets to compile a compact "Schema Digest" dictionary.
   - Extracts native data types, null percentages, unique element counts, and safe sample arrays without passing raw datasets or exposing customer records to LLM APIs.

4. **`rag.py` (In-Memory Cosine Similarity RAG)**:
   - Generates high-quality vector embeddings for compiled schema descriptions using `text-embedding-004`.
   - Employs a zero-dependency in-memory cosine similarity structure to calculate and rank columns matching the user's natural language questions.
   - Integrates conversational history with retrieved column metadata, responding to users via the fallback-secured Gemini wrapper.

5. **`test_router.py` (Unit Test Harness)**:
   - Programmatically runs unit test suites on key extractions, sequential rotation behaviors, backoff cycles, and final exhaustion exceptions.
   - Fully optimized for CMD/Powershell character sets (emoji-free console writes to avoid Unicode crashes).

6. **`sample_customers.csv` (Quick-Start Dataset)**:
   - A pre-built mock customer schema with numeric keys, text profiles, timestamps, PII data (first names, emails), and null row values to test data profiling and dictionary alerts.

---

## 💡 Step-by-Step Testing Walkthrough

Once the Streamlit interface loads in your browser, follow these steps to experience the agent:

1. **Configure API Keys**:
   - Go to the **Sidebar Dashboard**.
   - Input your Google AI API key in the password field.
   - *Tip*: You can input multiple fallback keys separated by commas (e.g., `key1,key2,key3`) to test rotation.

2. **Ingest and Profile Data (Tab 1)**:
   - Drag and drop or browse for the provided **`sample_customers.csv`** file in the upload zone.
   - Instant metrics will show total rows and columns, alongside a preview of your dataset.
   - Click **`Compile AI Data Dictionary`** to launch schema extraction.

3. **Check Out Fallback Broker (Resilience Test)**:
   - Turn on the **"Simulate 429 Quota Exceeded"** checkbox in the sidebar before compiling.
   - Click the generate button. You will see the **API Status Dashboard** instantly trigger a warning and automatically shift the active model (e.g., from `gemini-3.5-flash` to `gemini-1.5-flash`), while successfully completing the compilation.

4. **Verify Metadata & badge views (Tab 2)**:
   - Look at the enriched data dictionary table. Try double-clicking inside any description or business title field to change them; updates are saved immediately.
   - Scroll down to see the visual card explorer showing highlighted badges for PII alerts, logical data types, and quality warning checks (e.g., warning on empty emails!).
   - Click **Download as CSV** or **Download as JSON** to retrieve your completed catalog.

5. **Interact with the Schema Chat (Tab 3)**:
   - Select one of the quick pills (like "Where is user contact info stored?") or type a query in natural language.
   - Lexi will tell you which columns contain that data, highlight PII safety warnings, and expand a details tray showing the exact cosine similarity RAG match results!

---

## ❓ Troubleshooting & FAQs (Fresh PC Pitfalls)

* **Error:** `"python is not recognized as an internal or external command"`
  * **Cause:** You did not check the "Add python.exe to PATH" checkbox during Python installation.
  * **Fix:** Re-run the Python installer, select **Modify**, check the **Add to PATH** box, and complete the setup. Close and reopen your terminal afterwards!

* **Error:** `"Scripts cannot be loaded because running scripts is disabled on this system"` (PowerShell only)
  * **Cause:** Windows default security prevents running custom scripts in PowerShell.
  * **Fix:** Open PowerShell as Administrator, run: `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope LocalMachine`, and restart PowerShell. Or, simply use standard **Command Prompt (cmd)**.

* **Error:** `"streamlit is not recognized..."`
  * **Cause:** The script path is not set globally, or your virtual environment is not activated.
  * **Fix:** Always activate your virtual environment (`venv\Scripts\activate`) and launch the app using:
    ```cmd
    python -m streamlit run app.py
    ```

* **Error:** `ModuleNotFoundError: No module named '...'`
  * **Cause:** The packages were installed outside of the active virtual environment, or the command failed.
  * **Fix:** Ensure `(venv)` is shown at the start of your command line prompt, then run `python -m pip install -r requirements.txt` again.
