#!/bin/bash

# Exit immediately if a command exits with a non-zero status
set -e

echo "🚀 Starting Math Tutor environment setup using uv..."

# ---------------------------------------------------------------------
# 1. SETUP BACKEND (FastAPI + LangGraph)
# ---------------------------------------------------------------------
echo "📂 Setting up Backend..."
mkdir -p backend
cd backend

# Create requirements.in for backend dependencies
cat << 'EOF' > requirements.in
fastapi
uvicorn
langgraph
langchain-core
langchain-openai
pydantic
httpx
EOF

# Initialize virtual environment and sync dependencies
uv venv
uv pip compile requirements.in -o requirements.txt
uv pip sync requirements.txt

cd ..

# ---------------------------------------------------------------------
# 2. SETUP FRONTEND (Streamlit)
# ---------------------------------------------------------------------
echo "📂 Setting up Frontend..."
mkdir -p frontend
cd frontend

# Create requirements.in for frontend dependencies
cat << 'EOF' > requirements.in
streamlit
httpx
pydantic
EOF

# Initialize virtual environment and sync dependencies
uv venv
uv pip compile requirements.in -o requirements.txt
uv pip sync requirements.txt

cd ..

echo "✅ Setup complete! Backend and Frontend have distinct, isolated virtual environments."
echo "💡 To activate backend: cd backend && source .venv/bin/activate && python3 main.py"
echo "💡 To activate frontend: cd frontend && source .venv/bin/activate && streamlit run app.py"