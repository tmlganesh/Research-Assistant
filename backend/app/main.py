"""
FastAPI backend for RAG application
Provides document ingestion and query endpoints
"""

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import logging
from typing import List, Optional
import uvicorn

from .services.document_processor import DocumentProcessor
from .services.working_embedding_service import WorkingEmbeddingService
from .services.vector_store import VectorStore
from .services.llm_service import LLMService
from .config import get_settings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="RAG API",
    description="Retrieval-Augmented Generation API using HuggingFace, Qdrant, and OpenRouter",
    version="1.0.0"
)

# CORS middleware for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure properly for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize services
settings = get_settings()
document_processor = DocumentProcessor()
embedding_service = WorkingEmbeddingService(settings.hf_api_token)
vector_store = VectorStore(settings.qdrant_url, settings.qdrant_api_key)
llm_service = LLMService(settings.openrouter_api_key)


class QueryRequest(BaseModel):
    query: str
    top_k: Optional[int] = 5


class QueryResponse(BaseModel):
    answer: str
    sources: List[dict]


class IngestResponse(BaseModel):
    message: str
    doc_id: str
    chunks_processed: int


@app.on_event("startup")
async def startup_event():
    """Initialize vector store collection on startup"""
    try:
        await vector_store.initialize_collection()
        logger.info("Vector store collection initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize vector store: {e}")
        raise


@app.get("/")
async def root():
    """Health check endpoint"""
    return {"message": "RAG API is running", "status": "healthy"}


@app.post("/ingest", response_model=IngestResponse)
async def ingest_document(file: UploadFile = File(...)):
    """
    Ingest a document (PDF or text) into the vector store
    
    Args:
        file: Uploaded document file
        
    Returns:
        IngestResponse with processing details
    """
    try:
        logger.info(f"Processing file: {file.filename}")
        
        # Read and process document
        content = await file.read()
        doc_id, chunks = await document_processor.process_document(
            content, file.filename, file.content_type
        )
        
        if not chunks:
            raise HTTPException(status_code=400, detail="No content could be extracted from the document")
        
        # Generate embeddings for all chunks
        logger.info(f"Generating embeddings for {len(chunks)} chunks")
        embeddings = await embedding_service.get_embeddings([chunk["text"] for chunk in chunks])
        
        # Store in vector database
        await vector_store.store_embeddings(doc_id, chunks, embeddings)
        
        logger.info(f"Successfully processed document {file.filename} with {len(chunks)} chunks")
        
        return IngestResponse(
            message="Document processed successfully",
            doc_id=doc_id,
            chunks_processed=len(chunks)
        )
        
    except Exception as e:
        logger.error(f"Error processing document: {e}")
        raise HTTPException(status_code=500, detail=f"Error processing document: {str(e)}")


@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """
    Query the vector store and get an AI-generated response
    
    Args:
        request: Query request with search query and optional top_k
        
    Returns:
        QueryResponse with answer and source documents
    """
    try:
        logger.info(f"Processing query: {request.query}")
        
        # Generate embedding for the query
        query_embedding = await embedding_service.get_embeddings([request.query])
        
        if not query_embedding:
            raise HTTPException(status_code=500, detail="Failed to generate query embedding")
        
        # Search vector store for similar documents
        similar_docs = await vector_store.search_similar(
            query_embedding[0], 
            limit=request.top_k
        )
        
        if not similar_docs:
            return QueryResponse(
                answer="I couldn't find any relevant documents to answer your question.",
                sources=[]
            )
        
        # Generate response using LLM with retrieved context
        context_docs = [
            {
                "text": doc["text"],
                "source": doc["source"],
                "score": doc["score"]
            }
            for doc in similar_docs
        ]
        
        answer = await llm_service.generate_response(request.query, context_docs)
        
        logger.info(f"Generated response for query: {request.query}")
        
        return QueryResponse(
            answer=answer,
            sources=context_docs
        )
        
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")


@app.get("/collections/info")
async def get_collection_info():
    """Get information about the vector store collection"""
    try:
        info = await vector_store.get_collection_info()
        return info
    except Exception as e:
        logger.error(f"Error getting collection info: {e}")
        raise HTTPException(status_code=500, detail=f"Error getting collection info: {str(e)}")


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
