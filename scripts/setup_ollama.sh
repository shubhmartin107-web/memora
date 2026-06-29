#!/usr/bin/env bash
set -euo pipefail

echo "Setting up Ollama for local Memora usage..."

if ! command -v ollama &> /dev/null; then
    echo "Installing Ollama..."
    curl -fsSL https://ollama.com/install.sh | sh
fi

echo "Starting Ollama server..."
ollama serve &
OLLAMA_PID=$!
sleep 3

echo "Pulling default model (llama3.2)..."
ollama pull llama3.2

echo "Ollama is ready! PID: $OLLAMA_PID"
echo "Memora will automatically use Ollama at http://localhost:11434"
