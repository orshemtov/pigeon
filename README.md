# Pigeon

Semantic document search using PostgreSQL with pgvector. Ingest PDFs, HTML, or text files and query them with natural language.

## Prerequisites

- Docker
- Python 3.11+
- uv

## Setup

```bash
# Start PostgreSQL with pgvector
docker compose up -d

# Install dependencies
uv sync

# Run migrations
uv run alembic upgrade head
```

## Usage

```bash
# Ingest a document
uv run pigeon ingest path/to/document.pdf

# Ask questions
uv run pigeon ask "What is the main topic?"

# Interactive mode
uv run pigeon interactive

# List documents
uv run pigeon list

# Delete a document
uv run pigeon delete <id>
```
