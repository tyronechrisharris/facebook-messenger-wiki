#!/bin/bash
mkdir -p ./input ./output_wiki
echo "Building the Docker image for Apple Silicon..."
docker build --platform linux/arm64 -t messenger-wiki-builder .
echo "Starting the Wiki Builder..."
docker run --rm -it \
  --name wiki-builder \
  -v "$(pwd)/input:/app/input" \
  -v "$(pwd)/output_wiki:/app/output_wiki" \
  -e OLLAMA_BASE_URL="http://host.docker.internal:11434" \
  messenger-wiki-builder