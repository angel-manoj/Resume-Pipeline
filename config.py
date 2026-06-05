# config.py

# --- Ollama LLM settings ---
LLM_MODEL       = "llama3:latest"
LLM_BASE_URL    = "http://localhost:11434"
LLM_TEMPERATURE = 0.0
LLM_MAX_RETRIES = 3

# --- Paths ---
RESUME_FOLDER = "resumes"
OUTPUT_FOLDER = "output"

# --- Text extraction settings ---
MAX_CHARS_TO_LLM = 5000
MIN_TEXT_LENGTH  = 80

# --- Logging ---
LOG_FILE  = "pipeline.log"
LOG_LEVEL = "DEBUG"   # changed to DEBUG so we can see LLM raw responses