"""Ollama LLM provider implementation."""
import json
import logging
from typing import Any, Callable, Dict, List, Optional, Type, TypeVar

import ollama
from pydantic import BaseModel

from ..base import LLMProvider

logger = logging.getLogger(__name__)

T = TypeVar('T', bound=BaseModel)



class OllamaProvider(LLMProvider):
    """LLM provider for Ollama models."""
    
    def __init__(self, model: str, tools: list[Callable[..., Any]] = [], **kwargs):
        """Initialize the Ollama provider.
        
        Args:
            model: Model name (e.g., 'llama3.2:latest')
            tools: List of tools to be used by the model
            **kwargs: Additional Ollama client options
        """
        self.model = model
        self.client = ollama
        self._tools = {}
        self.update_tools(tools)
        self.options = kwargs
        self.tools = tools
        
        # Test connection
        try:
            self.client.list()
        except Exception as e:
            logger.error(f"Failed to connect to Ollama: {e}")
            raise RuntimeError("Failed to connect to Ollama. Is it running?")
    
    async def chat_structured(
        self,
        messages: List[Dict[str, str]],
        response_schema: Type[T],
        **kwargs
    ) -> T:
        """Get a structured response from the Ollama model."""
        try:
            # Convert Pydantic model to JSON schema
            schema = response_schema.model_json_schema()
            
            # Make the API call
            response = self.client.chat(
                model=self.model,
                messages=messages,
                format=schema,
                stream=False,
                **{**self.options, **kwargs}
            )
            
            # Parse and validate the response
            try:
                content = response['message']['content']
                return response_schema.model_validate_json(content)
            except Exception as e:
                logger.error(f"Failed to parse Ollama response: {e}")
                raise ValueError(f"Invalid response format from Ollama: {e}")
                
        except Exception as e:
            logger.error(f"Ollama API error: {e}")
            raise
    
    def update_tools(self, tools: List[Callable[..., Any]]) -> None:
        """Update the tools available to this provider.
        
        Args:
            tools: List of callable tools to make available
        """
        self._tools = {tool.__name__: tool for tool in tools if callable(tool)}
        self.tools = list(self._tools.values())
        logger.debug(f"Updated tools: {list(self._tools.keys())}")
    
    async def chat_with_tools(
        self,
        messages: List[Dict[str, str]],
        tools: Optional[List[Callable[..., Any]]] = None,
        **kwargs
    ) -> Any:
        """Chat with the Ollama model, allowing it to call tools."""
        try:
            # Make the API call with tools
            resp = self.client.chat(
                model=self.model,
                messages=messages,
                tools=self.tools,
                **{**self.options, **kwargs}
            )
            
            tool_call = resp.message.tool_calls[0]
            fn = next(f for f in self.tools if f.__name__ == tool_call.function.name)
            args = tool_call.function.arguments
            result = fn(**args)


            return result
            
        except Exception as e:
            logger.error(f"Ollama tool call error: {e}")
            raise
    
    async def generate_embeddings(
        self,
        texts: List[str],
        **kwargs
    ) -> List[List[float]]:
        """Generate embeddings using Ollama."""
        try:
            results = []
            for text in texts:
                response = self.client.embeddings(
                    model=self.model,
                    prompt=text,
                    **{**self.options, **kwargs}
                )
                results.append(response['embedding'])
            return results
        except Exception as e:
            logger.error(f"Ollama embeddings error: {e}")
            raise
