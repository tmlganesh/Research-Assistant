"""
Alternative embedding service using requests library
"""
import requests
import time
import logging
from typing import List

logger = logging.getLogger(__name__)


class SimpleEmbeddingService:
    """Simplified embedding service using requests"""
    
    def __init__(self, api_token: str):
        self.api_token = api_token
        self.api_url = "https://api-inference.huggingface.co/models/sentence-transformers/all-MiniLM-L6-v2"
        self.headers = {
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/json"
        }
    
    def get_embeddings_sync(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings synchronously"""
        all_embeddings = []
        
        for i, text in enumerate(texts):
            logger.info(f"Processing text {i+1}/{len(texts)}")
            
            payload = {"inputs": text}  # Simple string input
            
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    response = requests.post(
                        self.api_url,
                        headers=self.headers,
                        json=payload,
                        timeout=30
                    )
                    
                    if response.status_code == 200:
                        result = response.json()
                        
                        # Handle different response formats
                        if isinstance(result, list):
                            if len(result) > 0:
                                # If it's a matrix (tokens x dimensions), do mean pooling
                                if isinstance(result[0], list):
                                    if isinstance(result[0][0], (int, float)):
                                        # Already pooled
                                        embedding = result[0]
                                    else:
                                        # Need to pool
                                        embedding = [sum(token[j] for token in result) / len(result) 
                                                   for j in range(len(result[0]))]
                                else:
                                    embedding = result
                                
                                all_embeddings.append(embedding)
                                break
                        
                    elif response.status_code == 503:
                        # Model loading
                        wait_time = 2 ** attempt
                        logger.warning(f"Model loading, waiting {wait_time}s...")
                        time.sleep(wait_time)
                        continue
                    
                    else:
                        error_msg = response.text
                        logger.error(f"API error {response.status_code}: {error_msg}")
                        if attempt == max_retries - 1:
                            raise Exception(f"API error: {error_msg}")
                        time.sleep(2 ** attempt)
                
                except requests.exceptions.Timeout:
                    logger.warning(f"Timeout on attempt {attempt + 1}")
                    if attempt == max_retries - 1:
                        raise Exception("Max retries exceeded due to timeout")
                    time.sleep(2 ** attempt)
                
                except Exception as e:
                    logger.error(f"Attempt {attempt + 1} failed: {e}")
                    if attempt == max_retries - 1:
                        raise
                    time.sleep(2 ** attempt)
        
        logger.info(f"Successfully generated {len(all_embeddings)} embeddings")
        return all_embeddings
