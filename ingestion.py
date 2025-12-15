import logging
from datasets import load_dataset
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
# Switched import to Ollama
from langchain_ollama import OllamaEmbeddings
from config import Config
import shutil
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Ingestion")


def load_and_index_data():
    """
    1. Loads HF rag-mini-wikipedia
    2. Converts to Documents
    3. Splits text
    4. Embeds into ChromaDB using Ollama
    """
    if os.path.exists(Config.VECTOR_DB_PATH):
        logger.info(f"Removing existing DB at {Config.VECTOR_DB_PATH}")
        shutil.rmtree(Config.VECTOR_DB_PATH)

    logger.info(f"Loading dataset: {Config.DATASET_NAME} (text-corpus)")

    # FIX: Add "text-corpus" and change split to "passages"
    # We take the first 100 from the 'passages' split
    ds = load_dataset(Config.DATASET_NAME, "text-corpus", split="passages")

    docs = []
    for row in ds:
        # The screenshot shows the column is explicitly named 'passage'
        content = row.get('passage')
        if content:
            meta = {"id": row.get('id', 'N/A'), "title": "Wiki Entry"}  # Title isn't in the snippet, defaulting
            docs.append(Document(page_content=content, metadata=meta))

    logger.info(f"Loaded {len(docs)} raw documents.")

    # Splitting
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=Config.CHUNK_SIZE,
        chunk_overlap=Config.CHUNK_OVERLAP
    )
    splits = text_splitter.split_documents(docs)
    logger.info(f"Created {len(splits)} chunks.")

    # Embedding via Ollama
    logger.info("Initializing Ollama Embeddings...")
    embedding_model = OllamaEmbeddings(
        model=Config.EMBEDDING_MODEL_ID
    )

    logger.info("Creating Vector Store...")
    Chroma.from_documents(
        documents=splits,
        embedding=embedding_model,
        persist_directory=Config.VECTOR_DB_PATH
    )
    logger.info("Ingestion Complete.")


if __name__ == "__main__":
    load_and_index_data()