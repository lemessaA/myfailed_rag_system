import os
import chromadb
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer


class VectorDB:
    """
    A simple vector database wrapper using ChromaDB with HuggingFace embeddings.
    """

    def __init__(self, collection_name: str = None, embedding_model: str = None):
        """
        Initialize the vector database.

        Args:
            collection_name: Name of the ChromaDB collection
            embedding_model: HuggingFace model name for embeddings
        """
        # Get collection name from argument or environment variable (default: "rag_documents")
        self.collection_name = collection_name or os.getenv(
            "CHROMA_COLLECTION_NAME", "rag_documents"
        )

        # Get embedding model name from argument or environment variable (default: "sentence-transformers/all-MiniLM-L6-v2")
        self.embedding_model_name = embedding_model or os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )

        # Initialize ChromaDB persistent client to store vectors locally under ./chroma_db directory
        self.client = chromadb.PersistentClient(path="./chroma_db")

        # Load the embedding model (used to convert text to numerical vectors)
        print(f"Loading embedding model: {self.embedding_model_name}")
        self.embedding_model = SentenceTransformer(self.embedding_model_name)

        # Create or get an existing ChromaDB collection for storing document embeddings
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "RAG document collection"},
        )

        print(f"Vector database initialized with collection: {self.collection_name}")

    def chunk_text(self, text: str, chunk_size: int = 500) -> List[str]:
        """
        Split large text into smaller chunks based on character count.
        """
        # Split text into words
        words = text.split()

        chunks = []
        current_chunk = []

        # Track the length of each chunk
        current_length = 0
        for word in words:
            # If adding this word exceeds the chunk size, start a new chunk
            if current_length + len(word) + 1 > chunk_size:
                chunks.append(" ".join(current_chunk))  # Add completed chunk
                current_chunk = []  # Reset for next chunk
                current_length = 0

            current_chunk.append(word)
            current_length += len(word) + 1  # Count spaces too

        # Add the last remaining chunk if not empty
        if current_chunk:
            chunks.append(" ".join(current_chunk))

        return chunks

    def add_documents(self, documents: List[Dict[str, Any]]) -> None:
        """
        Add documents to the vector database.

        Args:
            documents: List of document dictionaries with 'content' and optional 'metadata'
        """
        print(f"Processing {len(documents)} documents...")

        # Prepare lists to store data before inserting into ChromaDB
        all_texts = []
        all_metadatas = []
        all_ids = []

        # Loop through each document in the input list
        for i, doc in enumerate(documents):
            content = doc.get("content", "")
            metadata = doc.get("metadata", {})

            # Skip empty documents
            if not content.strip():
                continue

            # Split document content into smaller chunks
            chunks = self.chunk_text(content)

            # For each chunk, create a unique ID and store metadata
            for j, chunk in enumerate(chunks):
                chunk_id = f"doc_{i}_chunk_{j}"  # Unique ID per chunk
                all_texts.append(chunk)
                all_metadatas.append(metadata)
                all_ids.append(chunk_id)

        # Generate embeddings for all text chunks using the loaded SentenceTransformer model
        print("Generating embeddings for document chunks...")
        embeddings = self.embedding_model.encode(all_texts).tolist()

        # Add embeddings, texts, IDs, and metadata to the ChromaDB collection
        self.collection.add(
            embeddings=embeddings,
            documents=all_texts,
            metadatas=all_metadatas,
            ids=all_ids,
        )

        print("Documents added to vector database successfully.")

    def search(self, query: str, n_results: int = 5) -> Dict[str, Any]:
        """
        Search for similar documents in the vector database.
        """
        print(f"Searching for top {n_results} results for query: '{query}'")

        # Convert the query into a vector using the same embedding model
        query_embedding = self.embedding_model.encode([query]).tolist()

        # Perform similarity search in the ChromaDB collection
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n_results,
        )

        # If no documents found, return empty structure
        if not results or "documents" not in results:
            print("No matching results found.")
            return {
                "documents": [],
                "metadatas": [],
                "distances": [],
                "ids": [],
            }

        # Safely extract lists from results and handle None values
        docs = results.get("documents") or []
        metas = results.get("metadatas") or []
        dists = results.get("distances") or []
        ids_list = results.get("ids") or []

        # Ensure we return inner lists (Chroma returns lists of lists), defaulting to empty lists when missing
        documents = docs[0] if isinstance(docs, list) and len(docs) > 0 and docs[0] is not None else []
        metadatas = metas[0] if isinstance(metas, list) and len(metas) > 0 and metas[0] is not None else []
        distances = dists[0] if isinstance(dists, list) and len(dists) > 0 and dists[0] is not None else []
        ids_res = ids_list[0] if isinstance(ids_list, list) and len(ids_list) > 0 and ids_list[0] is not None else []

        # Return dictionary containing documents, metadata, distances, and IDs
        return {
            "documents": documents,
            "metadatas": metadatas,
            "distances": distances,
            "ids": ids_res,
        }
