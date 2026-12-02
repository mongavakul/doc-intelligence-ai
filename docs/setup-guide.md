# MacBook Setup Guide (Apple Silicon)

## 1. Prerequisites

- macOS on Apple Silicon (M1/M2/M3/M4, 16 GB RAM recommended)
- Homebrew (`https://brew.sh`)
- Python 3.12+ (tested on Python 3.14.3)
- ~6 GB free disk space for `qwen3.5:4b` + `nomic-embed-text` + dependencies

## 2. Install Ollama & Pull Local Models

```bash
brew install ollama
```

Start Ollama with Apple Silicon KV-cache memory optimization:

```bash
OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve
```

In a second terminal, pull the default models:

```bash
ollama pull nomic-embed-text
ollama pull qwen3.5:4b
ollama list
```

## 3. Configure Python Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

## 4. Run Backend & Frontend

Terminal 1 (FastAPI Backend):

```bash
source .venv/bin/activate
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Terminal 2 (Streamlit Frontend):

```bash
source .venv/bin/activate
streamlit run frontend/app.py --server.port 8501 --server.address 127.0.0.1
```

Or use the combined launcher:

```bash
./scripts/start_mac.sh
```

- **Web UI:** http://127.0.0.1:8501
- **Swagger API Docs:** http://127.0.0.1:8000/docs

## 5. Optional Docker Compose Setup

If Docker Desktop / OrbStack is installed:

```bash
docker compose up --build -d
docker exec -it docuintelligence-ollama ollama pull nomic-embed-text
docker exec -it docuintelligence-ollama ollama pull qwen3.5:4b
```
