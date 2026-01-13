"""CLI application for document Q&A using pgvector."""

import asyncio
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.prompt import Confirm, Prompt
from rich.table import Table
from sqlalchemy import func, select
from sqlalchemy.orm import selectinload

from pigeon.config import settings
from pigeon.database import async_session_maker
from pigeon.document_loader import chunk_text, load_document
from pigeon.embeddings import generate_embedding, generate_embeddings_batch
from pigeon.models import Chunk, Document

app = typer.Typer(help="Document Q&A with pgvector")
console = Console()


@app.command()
def ingest(
    file_path: Path = typer.Argument(..., help="Path to the document to ingest"),
):
    """Ingest a document (PDF/HTML/TXT) into the database."""
    asyncio.run(_ingest_document(file_path))


async def _ingest_document(file_path: Path) -> None:
    """Async implementation of document ingestion."""
    if not file_path.exists():
        console.print(f"[red]Error: File not found: {file_path}[/red]")
        raise typer.Exit(1)

    console.print(f"\n[bold]Ingesting document:[/bold] {file_path.name}")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        # Load document
        task = progress.add_task("Loading document...", total=None)
        try:
            content, file_type = load_document(file_path)
            progress.update(task, completed=True)
        except ValueError as e:
            console.print(f"[red]Error: {e}[/red]")
            raise typer.Exit(1) from e

        # Chunk text
        task = progress.add_task("Chunking text...", total=None)
        chunks = chunk_text(content)
        progress.update(task, completed=True)
        console.print(f"[green]Created {len(chunks)} chunks[/green]")

        # Generate embeddings
        task = progress.add_task(f"Generating embeddings for {len(chunks)} chunks...", total=None)
        embeddings = generate_embeddings_batch(chunks)
        progress.update(task, completed=True)

        # Store in database
        task = progress.add_task("Storing in database...", total=None)
        async with async_session_maker() as session:
            # Create document
            doc = Document(
                filename=file_path.name,
                file_type=file_type,
                file_path=str(file_path.absolute()),
            )
            session.add(doc)
            await session.flush()

            # Create chunks
            for idx, (chunk_content, embedding) in enumerate(zip(chunks, embeddings, strict=True)):
                chunk = Chunk(
                    document_id=doc.id,
                    content=chunk_content,
                    chunk_index=idx,
                    embedding=embedding,
                )
                session.add(chunk)

            await session.commit()
            progress.update(task, completed=True)

        # Display summary
        table = Table(title="Ingestion Summary")
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="green")
        table.add_row("Document ID", str(doc.id))
        table.add_row("Filename", file_path.name)
        table.add_row("File Type", file_type)
        table.add_row("Chunks Created", str(len(chunks)))
        table.add_row("Embedding Model", settings.embedding_model)
        table.add_row("Embedding Dimensions", str(settings.embedding_dimensions))
        console.print(table)


@app.command()
def ask(
    question: str = typer.Argument(..., help="Question to ask about the documents"),
    top_k: int = typer.Option(5, help="Number of results to return"),
):
    """Ask a question and get relevant document chunks."""
    asyncio.run(_ask_question(question, top_k))


async def _ask_question(question: str, top_k: int) -> None:
    """Async implementation of question answering."""
    console.print(f"\n[bold]Question:[/bold] {question}\n")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Generating embedding for question...", total=None)
        query_embedding = generate_embedding(question)
        progress.update(task, completed=True)

        task = progress.add_task("Searching database...", total=None)
        async with async_session_maker() as session:
            # Use cosine distance for similarity search
            stmt = (
                select(Chunk, Chunk.embedding.cosine_distance(query_embedding).label("distance"))
                .options(selectinload(Chunk.document))
                .order_by("distance")
                .limit(top_k)
            )
            result = await session.execute(stmt)
            chunks_with_distance = result.all()
        progress.update(task, completed=True)

    if not chunks_with_distance:
        console.print("[yellow]No results found.[/yellow]")
        return

    console.print(f"[bold green]Found {len(chunks_with_distance)} relevant chunks:[/bold green]\n")

    for idx, (chunk, distance) in enumerate(chunks_with_distance, 1):
        # Convert distance to similarity score (closer to 1 is more similar)
        similarity = 1 - distance

        panel = Panel(
            f"[white]{chunk.content}[/white]\n\n"
            f"[dim]Source: {chunk.document.filename}[/dim]\n"
            f"[dim]Chunk: {chunk.chunk_index + 1}[/dim]\n"
            f"[dim]Similarity: {similarity:.4f}[/dim]",
            title=f"Result {idx}",
            title_align="left",
            border_style="blue",
        )
        console.print(panel)


@app.command()
def interactive():
    """Interactive Q&A mode - keep asking questions."""
    console.print("[bold]Interactive Q&A Mode[/bold]")
    console.print("Type your questions (or 'quit' to exit)\n")

    while True:
        question = Prompt.ask("[cyan]Question[/cyan]")

        if question.lower() in {"quit", "exit", "q"}:
            console.print("[yellow]Goodbye![/yellow]")
            break

        if not question.strip():
            continue

        asyncio.run(_ask_question(question, top_k=5))
        console.print()


@app.command()
def list():
    """List all ingested documents."""
    asyncio.run(_list_documents())


async def _list_documents() -> None:
    """Async implementation of document listing."""
    async with async_session_maker() as session:
        stmt = (
            select(Document, func.count(Chunk.id).label("chunk_count"))
            .outerjoin(Chunk)
            .group_by(Document.id)
            .order_by(Document.uploaded_at.desc())
        )
        result = await session.execute(stmt)
        docs_with_counts = result.all()

    if not docs_with_counts:
        console.print("[yellow]No documents found.[/yellow]")
        return

    table = Table(title="Ingested Documents")
    table.add_column("ID", style="cyan")
    table.add_column("Filename", style="white")
    table.add_column("Type", style="magenta")
    table.add_column("Chunks", style="green")
    table.add_column("Uploaded At", style="blue")

    for doc, chunk_count in docs_with_counts:
        table.add_row(
            str(doc.id),
            doc.filename,
            doc.file_type,
            str(chunk_count),
            doc.uploaded_at.strftime("%Y-%m-%d %H:%M"),
        )

    console.print(table)


@app.command()
def delete(
    doc_id: int = typer.Argument(..., help="Document ID to delete"),
    force: bool = typer.Option(False, "--force", "-f", help="Skip confirmation"),
):
    """Delete a document and its chunks."""
    asyncio.run(_delete_document(doc_id, force))


async def _delete_document(doc_id: int, force: bool) -> None:
    """Async implementation of document deletion."""
    async with async_session_maker() as session:
        stmt = select(Document).where(Document.id == doc_id).options(selectinload(Document.chunks))
        result = await session.execute(stmt)
        doc = result.scalar_one_or_none()

        if not doc:
            console.print(f"[red]Error: Document with ID {doc_id} not found.[/red]")
            raise typer.Exit(1)

        chunk_count = len(doc.chunks)

        if not force:
            confirmed = Confirm.ask(f"Delete document '{doc.filename}' with {chunk_count} chunks?")
            if not confirmed:
                console.print("[yellow]Cancelled.[/yellow]")
                return

        await session.delete(doc)
        await session.commit()

        console.print(f"[green]Deleted document '{doc.filename}' and {chunk_count} chunks.[/green]")


if __name__ == "__main__":
    app()
