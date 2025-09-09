"""
Document processing service for handling PDF and text files
"""

import PyPDF2
import io
import uuid
from typing import List, Dict, Tuple
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Handles document processing and text chunking"""
    
    def __init__(self, max_chunk_size: int = 512, chunk_overlap: int = 50):
        self.max_chunk_size = max_chunk_size
        self.chunk_overlap = chunk_overlap
    
    async def process_document(
        self, 
        content: bytes, 
        filename: str, 
        content_type: str
    ) -> Tuple[str, List[Dict]]:
        """
        Process a document and return document ID and chunks
        
        Args:
            content: Raw file content
            filename: Original filename
            content_type: MIME type of the file
            
        Returns:
            Tuple of (document_id, list_of_chunks)
        """
        doc_id = str(uuid.uuid4())
        
        try:
            # Extract text based on file type
            if content_type == "application/pdf" or filename.lower().endswith('.pdf'):
                text = self._extract_text_from_pdf(content)
            elif content_type.startswith("text/") or filename.lower().endswith(('.txt', '.md')):
                text = content.decode('utf-8')
            else:
                # Try to decode as text anyway
                try:
                    text = content.decode('utf-8')
                except UnicodeDecodeError:
                    raise ValueError(f"Unsupported file type: {content_type}")
            
            if not text.strip():
                raise ValueError("No text content found in document")
            
            # Split text into chunks
            chunks = self._create_chunks(text, filename, doc_id)
            
            logger.info(f"Processed document {filename}: {len(chunks)} chunks created")
            return doc_id, chunks
            
        except Exception as e:
            logger.error(f"Error processing document {filename}: {e}")
            raise
    
    def _extract_text_from_pdf(self, content: bytes) -> str:
        """Extract text from PDF content"""
        try:
            pdf_file = io.BytesIO(content)
            reader = PyPDF2.PdfReader(pdf_file)
            
            text = ""
            for page_num, page in enumerate(reader.pages):
                page_text = page.extract_text()
                if page_text:
                    text += f"[Page {page_num + 1}]\n{page_text}\n\n"
            
            return text.strip()
            
        except Exception as e:
            logger.error(f"Error extracting text from PDF: {e}")
            raise ValueError(f"Failed to extract text from PDF: {str(e)}")
    
    def _create_chunks(self, text: str, filename: str, doc_id: str) -> List[Dict]:
        """
        Split text into overlapping chunks
        
        Args:
            text: Full document text
            filename: Original filename
            doc_id: Document ID
            
        Returns:
            List of chunk dictionaries
        """
        chunks = []
        
        # Simple sentence-based chunking
        sentences = text.split('.')
        current_chunk = ""
        chunk_index = 0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
                
            # Check if adding this sentence would exceed max size
            potential_chunk = current_chunk + ". " + sentence if current_chunk else sentence
            
            if len(potential_chunk) <= self.max_chunk_size:
                current_chunk = potential_chunk
            else:
                # Save current chunk if it has content
                if current_chunk:
                    chunks.append(self._create_chunk_dict(
                        current_chunk, filename, doc_id, chunk_index
                    ))
                    chunk_index += 1
                
                # Start new chunk with current sentence
                current_chunk = sentence
        
        # Add the last chunk
        if current_chunk:
            chunks.append(self._create_chunk_dict(
                current_chunk, filename, doc_id, chunk_index
            ))
        
        return chunks
    
    def _create_chunk_dict(
        self, 
        text: str, 
        filename: str, 
        doc_id: str, 
        chunk_index: int
    ) -> Dict:
        """Create a chunk dictionary with metadata"""
        return {
            "text": text.strip(),
            "source": filename,
            "doc_id": doc_id,
            "chunk_index": chunk_index,
            "created_at": datetime.now().isoformat(),
            "chunk_id": f"{doc_id}_{chunk_index}"
        }
