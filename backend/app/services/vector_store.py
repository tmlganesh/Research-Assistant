"""
Vector store service using Qdrant Cloud
"""

from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import PointStruct, VectorParams, Distance
import logging
from typing import List, Dict, Optional
import uuid

logger = logging.getLogger(__name__)


class VectorStore:
    """Service for managing vector storage with Qdrant Cloud"""
    
    def __init__(self, qdrant_url: str, api_key: str, collection_name: str = "documents"):
        self.client = QdrantClient(
            url=qdrant_url,
            api_key=api_key
        )
        self.collection_name = collection_name
    
    async def initialize_collection(self):
        """Initialize the Qdrant collection if it doesn't exist"""
        try:
            # Check if collection exists
            collections = self.client.get_collections()
            collection_names = [col.name for col in collections.collections]
            
            if self.collection_name not in collection_names:
                logger.info(f"Creating collection: {self.collection_name}")
                
                # Create collection with vector configuration
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=384,  # Dimension for all-MiniLM-L6-v2
                        distance=Distance.COSINE
                    )
                )
                logger.info(f"Collection {self.collection_name} created successfully")
            else:
                logger.info(f"Collection {self.collection_name} already exists")
                
        except Exception as e:
            logger.error(f"Error initializing collection: {e}")
            raise
    
    async def store_embeddings(
        self, 
        doc_id: str, 
        chunks: List[Dict], 
        embeddings: List[List[float]]
    ):
        """
        Store document chunks and their embeddings in Qdrant
        
        Args:
            doc_id: Document identifier
            chunks: List of chunk dictionaries with metadata
            embeddings: List of embedding vectors
        """
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings")
        
        try:
            points = []
            for chunk, embedding in zip(chunks, embeddings):
                point = PointStruct(
                    id=str(uuid.uuid4()),
                    vector=embedding,
                    payload={
                        "text": chunk["text"],
                        "source": chunk["source"],
                        "doc_id": doc_id,
                        "chunk_index": chunk["chunk_index"],
                        "created_at": chunk["created_at"],
                        "chunk_id": chunk["chunk_id"]
                    }
                )
                points.append(point)
            
            # Batch insert points
            self.client.upsert(
                collection_name=self.collection_name,
                points=points
            )
            
            logger.info(f"Stored {len(points)} embeddings for document {doc_id}")
            
        except Exception as e:
            logger.error(f"Error storing embeddings: {e}")
            raise
    
    async def search_similar(
        self, 
        query_embedding: List[float], 
        limit: int = 5,
        score_threshold: float = 0.0
    ) -> List[Dict]:
        """
        Search for similar documents using vector similarity
        
        Args:
            query_embedding: Query vector
            limit: Maximum number of results to return
            score_threshold: Minimum similarity score
            
        Returns:
            List of similar documents with metadata and scores
        """
        try:
            search_result = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_embedding,
                limit=limit,
                score_threshold=score_threshold
            )
            
            results = []
            for point in search_result:
                result = {
                    "id": point.id,
                    "score": point.score,
                    "text": point.payload.get("text", ""),
                    "source": point.payload.get("source", ""),
                    "doc_id": point.payload.get("doc_id", ""),
                    "chunk_index": point.payload.get("chunk_index", 0),
                    "created_at": point.payload.get("created_at", "")
                }
                results.append(result)
            
            logger.info(f"Found {len(results)} similar documents")
            return results
            
        except Exception as e:
            logger.error(f"Error searching similar documents: {e}")
            raise
    
    async def get_collection_info(self) -> Dict:
        """Get information about the collection"""
        try:
            info = self.client.get_collection(self.collection_name)
            return {
                "name": self.collection_name,
                "vectors_count": info.vectors_count,
                "points_count": info.points_count,
                "status": info.status,
                "config": {
                    "vector_size": info.config.params.vectors.size,
                    "distance": info.config.params.vectors.distance.value
                }
            }
        except Exception as e:
            logger.error(f"Error getting collection info: {e}")
            raise
    
    async def delete_document(self, doc_id: str):
        """Delete all chunks for a specific document"""
        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="doc_id",
                                match=models.MatchValue(value=doc_id)
                            )
                        ]
                    )
                )
            )
            logger.info(f"Deleted document {doc_id} from collection")
        except Exception as e:
            logger.error(f"Error deleting document {doc_id}: {e}")
            raise
