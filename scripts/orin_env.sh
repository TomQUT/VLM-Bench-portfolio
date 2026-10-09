# Sourced by the Orin scripts: keeps the venv, ollama, its models and the
# Hugging Face cache inside this repo folder, and ollama on port 11435.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$ROOT/.venv/bin:$ROOT/ollama/bin:$PATH"
export OLLAMA_HOST="127.0.0.1:11435"
export OLLAMA_MODELS="$ROOT/ollama/models"
export HF_HOME="$ROOT/.hf"
# The Jetson torch build needs libcudss, which JetPack does not ship.
export LD_LIBRARY_PATH="$ROOT/.venv/lib/python3.10/site-packages/nvidia/cu12/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
