import logging
import os

# Configure logging BEFORE importing other modules
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

import initialise_qdrant_index
import chunk_inserter
import document_loader
import document_splitter
from qdrant_client import QdrantClient

logger = logging.getLogger("main")

if __name__ == "__main__":
    # Initialise Qdrant index and load vector store based on environment (production or local)
    if os.getenv("QDRANT_ENV") == "production":
        api_key = os.environ["OPENAI_API_KEY"]
        model_name = os.getenv("OPENAI_MODEL_NAME", "text-embedding-3-small")

        client = QdrantClient(
            url=os.getenv("QDRANT_URL", "http://qdrant"),
            api_key=os.getenv("QDRANT_API_KEY"),
        )
        initialise_qdrant_index.initialise_production_qdrant_index(
            client=client,
            api_key=api_key,
            model_name=model_name,
        )
        vectorstore = chunk_inserter.get_vector_store(client=client, api_key=api_key, model_name=model_name)
    else:
        initialise_qdrant_index.initialise_local_qdrant_index()
        client = QdrantClient(
            url=os.getenv("QDRANT_HOST", "qdrant"),
            port=int(os.getenv("QDRANT_PORT", 6333)),
        )
        vectorstore = chunk_inserter.get_local_vector_store(client=client)

    logger.info("attempting to load documents from folder")
    # Load and split documents into chunks before bulk upload
    documents = document_loader.load_documents_from_folder("path/to/your/folder") 

    # Use recursive splitting to break documents into chunks for testing
    chunks = document_splitter.recursive_splitter(documents)

    chunk_inserter.bulk_upload_chunks(
        chunks=chunks,  # Replace with your list of Document chunks
        vectorstore=vectorstore,
    )