# Builds the vector database used by the RAG tool.
# Adapted from the course script LangChain_Scripts/P4_VectorDBInit.py:
#   same pipeline (PyPDFLoader -> embeddings -> Chroma with cosine similarity, persisted to disk),
#   with Gemini embeddings, lecture/page metadata for citations, batching with retries for the
#   free-tier rate limits, and the folder path taken from .env instead of being hard-coded.
#
# Run once before using the assistant:
#     python -m study_assistant.vector_db_init            # build (skips if already built)
#     python -m study_assistant.vector_db_init --rebuild  # delete and rebuild

import argparse
import os
import re
import shutil
import time
import warnings

from langchain_chroma import Chroma  # Vector database for storing embeddings

from study_assistant import config
from study_assistant.utils.llms import get_embeddings

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from langchain_community.document_loaders import PyPDFLoader  # Loads and parses PDF files


def lecture_label(filename: str) -> str:
    """
    Short lecture name used in citations: 'COE548_L7.pdf' -> 'L7', 'COE548_Sampling.pdf' -> 'Sampling'.
    """
    return re.sub(r"^COE548_", "", filename.rsplit(".", 1)[0])


def get_vector_store(embeddings=None) -> Chroma:
    """
    Open (or create) the persistent Chroma collection.

    Chroma is an open-source embedding database. It indexes the vectors with an HNSW graph for fast
    approximate nearest-neighbour search; we compare vectors with cosine similarity (lecture L7).

    Args:
        embeddings: The embedding model. Default: Gemini embeddings.

    Returns:
        Chroma: The vector store.
    """
    return Chroma(
        collection_name=config.COLLECTION_NAME,           # Name of the collection to store vectors
        embedding_function=embeddings or get_embeddings(),  # Function to generate embeddings
        persist_directory=str(config.VECTOR_DB_DIR),      # Directory to save the database
        collection_metadata={"hnsw:space": "cosine"},     # Use cosine similarity for comparisons
    )


def load_lecture_pages(directory_path=None) -> list:
    """
    Load every PDF in the lectures folder; one Document per slide (page).

    Args:
        directory_path: Folder that contains the PDF files. Default: LECTURES_DIR from .env.

    Returns:
        list[Document]: The non-empty pages, with `lecture`, `source` and `page` metadata.
    """
    directory_path = directory_path or config.LECTURES_DIR
    documents = []
    # Loop through all PDF files in the directory
    for filename in sorted(os.listdir(directory_path)):
        # Check if the file is a PDF
        if filename.lower().endswith(".pdf"):
            file_path = os.path.join(directory_path, filename)
            # Load and parse the PDF into documents (one per page)
            pages = PyPDFLoader(file_path).load()
            for page in pages:
                page.metadata = {
                    "lecture": lecture_label(filename),
                    "source": filename,
                    "page": int(page.metadata.get("page", 0)) + 1,  # 1-based page number
                }
            pages = [p for p in pages if p.page_content.strip()]
            documents.extend(pages)
            print(f"  loaded {filename:<28} {len(pages):>3} pages")
    if not documents:
        raise FileNotFoundError(f"No PDF files found in {directory_path}")
    return documents


def build_vector_db(rebuild: bool = False, batch_size: int = 50, embeddings=None) -> int:
    """
    Embed all lecture pages into Chroma.

    Args:
        rebuild (bool): Delete the existing database first.
        batch_size (int): Pages embedded per request.
        embeddings: Embedding model override (used by the tests).

    Returns:
        int: Number of documents in the collection.
    """
    if rebuild and config.VECTOR_DB_DIR.exists():
        shutil.rmtree(config.VECTOR_DB_DIR)

    vector_store = get_vector_store(embeddings)
    existing = vector_store._collection.count()
    if existing and not rebuild:
        print(f"Vector DB already contains {existing} documents (use --rebuild to recreate it).")
        return existing

    documents = load_lecture_pages()
    print(f"Embedding {len(documents)} pages into {config.VECTOR_DB_DIR} ...")
    for i in range(0, len(documents), batch_size):
        batch = documents[i:i + batch_size]
        for attempt in range(5):  # retry with backoff (free-tier rate limits)
            try:
                # Add the documents to the vector store with their embeddings
                vector_store.add_documents(batch)
                break
            except Exception as error:  # noqa: BLE001
                wait = 5 * 2 ** attempt
                print(f"  {type(error).__name__}: retrying in {wait}s")
                time.sleep(wait)
        else:
            raise RuntimeError("Embedding failed repeatedly. Check your GOOGLE_API_KEY and quota.")
        print(f"  embedded {min(i + batch_size, len(documents))}/{len(documents)}")

    count = vector_store._collection.count()
    print(f"Done: collection '{config.COLLECTION_NAME}' holds {count} documents.")
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the COE548 lecture vector database")
    parser.add_argument("--rebuild", action="store_true", help="delete and rebuild the database")
    args = parser.parse_args()
    build_vector_db(rebuild=args.rebuild)

    # Example similarity search, as at the end of P4_VectorDBInit.py
    for doc in get_vector_store().similarity_search(query="byte pair encoding", k=3):
        print(f"[{doc.metadata['lecture']}, p.{doc.metadata['page']}] {doc.page_content[:100]!r}")
