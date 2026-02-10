@echo off
echo "Setting environment for CPU-only execution..."

set EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
set EMBEDDING_BATCH_SIZE=8
set EMBEDDING_DEVICE=cpu

echo "Activating virtual environment..."
call env\Scripts\activate.bat

echo "Starting the application..."
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
