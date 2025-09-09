"""
Embedding service using HuggingFace Inference API
"""

import aiohttp
import asyncio
import logging
from typing import List, Optional
import json

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Service for generating embeddings using HuggingFace API"""
    
    def __init__(self, api_token: str):
        self.api_token = api_token
        self.api_url = "https://api-inference.huggingface.co/models/sentence-transformers/all-MiniLM-L6-v2"
        self.headers = {
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/json"
        }
    
    async def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of texts
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            List of embedding vectors
        """
        if not texts:
            return []
        
        try:
            # Process texts in batches if needed (HF API can handle multiple inputs)
            embeddings = []
            batch_size = 10  # Adjust based on API limits
            
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                batch_embeddings = await self._get_batch_embeddings(batch)
                embeddings.extend(batch_embeddings)
            
            logger.info(f"Generated embeddings for {len(texts)} texts")
            return embeddings
            
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise
    
    async def _get_batch_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings for a batch of texts"""
        # For sentence-transformers models, send all texts at once
        payload = {
            "inputs": texts,  # Direct list of strings
            "options": {
                "wait_for_model": True,
                "use_cache": True
            }
        }
        
        return await self._make_api_request(payload, len(texts))
    
    async def _make_api_request(self, payload: dict, expected_count: int) -> List[List[float]]:
        """Make API request to HuggingFace"""
        async with aiohttp.ClientSession() as session:
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    async with session.post(
                        self.api_url,
                        headers=self.headers,
                        json=payload,
                        timeout=aiohttp.ClientTimeout(total=60)  # Increased timeout
                    ) as response:
                        
                        if response.status == 200:
                            result = await response.json()
                            return self._process_response(result, expected_count)
                        
                        elif response.status == 503:
                            # Model is loading, wait and retry
                            error_text = await response.text()
                            logger.warning(f"Model loading, retrying in {2 ** attempt} seconds: {error_text}")
                            await asyncio.sleep(2 ** attempt)
                            continue
                        
                        else:
                            error_text = await response.text()
                            raise Exception(f"HuggingFace API error {response.status}: {error_text}")
                
                except asyncio.TimeoutError:
                    logger.warning(f"Timeout on attempt {attempt + 1}, retrying...")
                    if attempt == max_retries - 1:
                        raise Exception("Max retries exceeded for embedding generation")
                    await asyncio.sleep(2 ** attempt)
                
                except Exception as e:
                    if attempt == max_retries - 1:
                        raise
                    logger.warning(f"Attempt {attempt + 1} failed: {e}, retrying...")
                    await asyncio.sleep(2 ** attempt)
            
            raise Exception("Failed to get embeddings after all retries")
    
    def _process_response(self, result: any, expected_count: int) -> List[List[float]]:
        """Process the API response to extract embeddings"""
        try:
            if isinstance(result, list):
                if len(result) == expected_count:
                    # Each item should be an embedding vector
                    embeddings = []
                    for item in result:
                        if isinstance(item, list) and len(item) > 0:
                            # Check if it's already a 1D vector or needs pooling
                            if isinstance(item[0], (int, float)):
                                # Already a flat embedding vector
                                embeddings.append(item)
                            else:
                                # Needs mean pooling (token-level embeddings)
                                if len(item) > 0 and len(item[0]) > 0:
                                    pooled = [sum(token[i] for token in item) / len(item) 
                                            for i in range(len(item[0]))]
                                    embeddings.append(pooled)
                        else:
                            raise ValueError(f"Invalid embedding format for item: {type(item)}")
                    return embeddings
                elif len(result) == 1 and expected_count == 1:
                    # Single embedding case
                    item = result[0]
                    if isinstance(item, list):
                        if isinstance(item[0], (int, float)):
                            return [item]
                        else:
                            # Mean pooling needed
                            if len(item) > 0 and len(item[0]) > 0:
                                pooled = [sum(token[i] for token in item) / len(item) 
                                        for i in range(len(item[0]))]
                                return [pooled]
                else:
                    raise ValueError(f"Response count mismatch: got {len(result)}, expected {expected_count}")
            else:
                raise ValueError(f"Unexpected response type: {type(result)}")
        except Exception as e:
            logger.error(f"Error processing response: {e}, response: {result}")
            raise
    
    async def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings from this model"""
        try:
            # Test with a simple text to get dimension
            test_embedding = await self.get_embeddings(["test"])
            if test_embedding:
                return len(test_embedding[0])
            else:
                # Default dimension for all-MiniLM-L6-v2
                return 384
        except Exception:
            # Fallback to known dimension
            return 384
