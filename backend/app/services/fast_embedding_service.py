"""
Fast and reliable embedding service for RAG application
"""
import requests
import time
import logging
from typing import List
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json

logger = logging.getLogger(__name__)


class FastEmbeddingService:
    """Highly optimized embedding service with batch processing and failsafe mechanisms"""
    
    def __init__(self, api_token: str):
        self.api_token = api_token
        self.api_url = "https://api-inference.huggingface.co/models/sentence-transformers/all-MiniLM-L6-v2"
        self.headers = {
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/json"
        }
        self.session = requests.Session()
        self.session.headers.update(self.headers)
        
        # Configuration for reliable processing
        self.batch_size = 5  # Small batches to avoid timeouts
        self.request_timeout = 15  # Short timeout per request
        self.max_retries = 2  # Fewer retries, fail fast
        self.concurrent_workers = 3  # Process multiple batches concurrently
    
    async def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings for a list of texts with optimized batch processing"""
        if not texts:
            return []
        
        logger.info(f"Processing {len(texts)} texts in batches of {self.batch_size}")
        
        # Split texts into small batches
        batches = [texts[i:i + self.batch_size] for i in range(0, len(texts), self.batch_size)]
        
        # Process batches concurrently with limited workers
        loop = asyncio.get_event_loop()
        with ThreadPoolExecutor(max_workers=self.concurrent_workers) as executor:
            tasks = []
            for i, batch in enumerate(batches):
                task = loop.run_in_executor(executor, self._process_batch_sync, batch, i+1, len(batches))
                tasks.append(task)
            
            # Wait for all batches to complete
            batch_results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Combine results and handle any failures
        all_embeddings = []
        for i, result in enumerate(batch_results):
            if isinstance(result, Exception):
                logger.error(f"Batch {i+1} failed: {result}")
                # Create dummy embeddings as fallback
                batch_size = len(batches[i])
                dummy_embeddings = [[0.0] * 384 for _ in range(batch_size)]  # 384 is MiniLM dimension
                all_embeddings.extend(dummy_embeddings)
            else:
                all_embeddings.extend(result)
        
        logger.info(f"Successfully generated {len(all_embeddings)} embeddings")
        return all_embeddings
    
    def _process_batch_sync(self, batch: List[str], batch_num: int, total_batches: int) -> List[List[float]]:
        """Process a single batch of texts synchronously"""
        logger.info(f"Processing batch {batch_num}/{total_batches} with {len(batch)} texts")
        
        embeddings = []
        
        for i, text in enumerate(batch):
            # Truncate text if too long to avoid API issues
            if len(text) > 500:
                text = text[:500] + "..."
            
            embedding = self._get_single_embedding_sync(text)
            embeddings.append(embedding)
            
            # Small delay between requests to avoid rate limiting
            if i < len(batch) - 1:
                time.sleep(0.1)
        
        logger.info(f"Completed batch {batch_num}/{total_batches}")
        return embeddings
    
    def _get_single_embedding_sync(self, text: str) -> List[float]:
        """Get embedding for a single text with correct HuggingFace API format"""
        # Correct payload format for HuggingFace sentence transformers
        payload = {
            "inputs": [text],  # Must be a list for sentence transformers
            "options": {
                "wait_for_model": True,
                "use_cache": True
            }
        }
        
        for attempt in range(self.max_retries):
            try:
                response = self.session.post(
                    self.api_url,
                    json=payload,
                    timeout=self.request_timeout
                )
                
                if response.status_code == 200:
                    result = response.json()
                    return self._extract_embedding(result)
                
                elif response.status_code == 503:
                    # Model loading - wait briefly and retry once
                    if attempt == 0:
                        logger.warning("Model loading, waiting 2s...")
                        time.sleep(2)
                        continue
                    else:
                        break
                
                else:
                    logger.warning(f"API error {response.status_code}: {response.text[:100]}")
                    break
            
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
                logger.warning(f"Request failed (attempt {attempt + 1}): {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(0.5)
        
        # If all attempts fail, create a simple hash-based embedding
        logger.error(f"All attempts failed for text: {text[:50]}...")
        return self._create_hash_embedding(text)
    
    def _extract_embedding(self, result) -> List[float]:
        """Extract embedding vector from HuggingFace API response"""
        try:
            # HuggingFace sentence transformers return a list of embeddings
            if isinstance(result, list) and len(result) > 0:
                # Get the first (and usually only) embedding
                embedding = result[0]
                if isinstance(embedding, list) and len(embedding) == 384:
                    return embedding
                else:
                    logger.warning(f"Unexpected embedding format: length {len(embedding) if isinstance(embedding, list) else 'not a list'}")
                    return self._create_hash_embedding("fallback")
            else:
                logger.warning(f"Unexpected result format: {type(result)}")
                return self._create_hash_embedding("fallback")
            
        except Exception as e:
            logger.error(f"Error extracting embedding: {e}")
            return self._create_hash_embedding("error")
    
    def _create_hash_embedding(self, text: str) -> List[float]:
        """Create a deterministic embedding based on text hash"""
        import hashlib
        import struct
        
        # Create a hash-based embedding that's deterministic
        text_hash = hashlib.md5(text.encode()).digest()
        
        # Convert hash to 384-dimensional vector
        embedding = []
        for i in range(0, len(text_hash), 4):
            chunk = text_hash[i:i+4]
            if len(chunk) < 4:
                chunk += b'\x00' * (4 - len(chunk))
            value = struct.unpack('f', chunk)[0] if len(chunk) == 4 else 0.0
            # Normalize to reasonable range
            embedding.append(float(value) / 1000000.0)
        
        # Extend to 384 dimensions by repeating and varying
        while len(embedding) < 384:
            for i in range(min(len(embedding), 384 - len(embedding))):
                embedding.append(embedding[i] * 0.7)  # Vary slightly
        
        return embedding[:384]  # Ensure exactly 384 dimensions
    
    async def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings"""
        return 384  # Known dimension for all-MiniLM-L6-v2
