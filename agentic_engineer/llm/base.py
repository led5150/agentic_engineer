"""Base classes for LLM providers."""
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Type, TypeVar, Union

from pydantic import BaseModel

T = TypeVar('T', bound=BaseModel)

class LLMProvider(ABC):
    """Abstract base class for LLM providers.
    
    All LLM providers must implement these methods to be compatible with the agent system.
    """
    
    @abstractmethod
    async def chat_structured(
        self,
        messages: List[Dict[str, str]],
        response_model: Type[T],
        **kwargs
    ) -> T:
        """Get a structured response from the LLM.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            response_model: Pydantic model for the expected response structure
            **kwargs: Additional provider-specific arguments
            
        Returns:
            An instance of response_model with the LLM's response
        """
        pass
    
    @abstractmethod
    async def chat_with_tools(
        self,
        messages: List[Dict[str, str]],
        tools: Optional[List[Callable[..., Any]]] = None,
        **kwargs
    ) -> Any:
        """Chat with tools available to the LLM.
        
        Args:
            messages: List of message dictionaries with 'role' and 'content'
            tools: List of callable tools to make available
            **kwargs: Additional provider-specific arguments
            
        Returns:
            The LLM's response, which may include tool calls
        """
        pass
        
    @abstractmethod
    def update_tools(self, tools: List[Callable[..., Any]]) -> None:
        """Update the tools available to this provider.
        
        Args:
            tools: List of callable tools to make available
            
        Note:
            This method should be called whenever the available tools change.
            The provider should update its internal state to make these tools
            available for subsequent chat_with_tools calls.
        """
        pass
    
    @abstractmethod
    async def generate_embeddings(
        self,
        texts: List[str],
        **kwargs
    ) -> List[List[float]]:
        """Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings to embed
            **kwargs: Additional provider-specific arguments
            
        Returns:
            List of embedding vectors (one per input text)
        """
        pass
