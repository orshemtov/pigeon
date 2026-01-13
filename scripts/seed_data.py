"""Seed the database with sample documents."""

import asyncio
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from pigeon.database import async_session_maker
from pigeon.document_loader import chunk_text, load_document
from pigeon.embeddings import generate_embeddings_batch
from pigeon.models import Chunk, Document

console = Console()


async def ingest_document(file_path: Path) -> None:
    """Ingest a single document."""
    console.print(f"[cyan]Processing:[/cyan] {file_path.name}")

    # Load document
    content, file_type = load_document(file_path)

    # Chunk text
    chunks = chunk_text(content)
    console.print(f"  [dim]Created {len(chunks)} chunks[/dim]")

    # Generate embeddings
    embeddings = generate_embeddings_batch(chunks)

    # Store in database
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
        console.print(f"  [green]✓ Ingested document ID {doc.id}[/green]")


async def main():
    """Main function to seed all sample documents."""
    console.print("[bold]Seeding database with sample documents[/bold]\n")

    # Get sample documents directory
    sample_docs_dir = Path(__file__).parent.parent / "data" / "sample_docs"

    # Find all text files in the sample_docs directory
    text_files = list(sample_docs_dir.glob("*.txt"))

    if not text_files:
        console.print("[yellow]No sample documents found in data/sample_docs/[/yellow]")
        return

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task(
            "Loading embedding model...",
            total=None,
        )

        # Pre-load the embedding model (this will be cached)
        from pigeon.embeddings import get_model

        get_model()
        progress.update(task, completed=True)

    console.print()

    # Ingest each document
    for file_path in text_files:
        try:
            await ingest_document(file_path)
        except Exception as e:
            console.print(f"  [red]✗ Error: {e}[/red]")

    console.print("\n[bold green]✓ Seeding complete![/bold green]")
    console.print(f"[dim]Ingested {len(text_files)} documents[/dim]")


if __name__ == "__main__":
    asyncio.run(main())
