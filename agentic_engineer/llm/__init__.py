"""LLM provider implementations for the agentic engineer system.

This package provides a unified interface for different LLM providers (OpenAI, Ollama, etc.)
that can be used by agents for natural language understanding and generation.
"""
import logging
import importlib
from typing import Any, Dict, Optional, Type, TypeVar, Union, List, Callable

from pydantic import BaseModel

from .base import LLMProvider
from .providers.ollama import OllamaProvider
from .providers.openai import OpenAIProvider

# Re-export types
try:
    from openai.types.chat import ChatCompletionMessageParam
    from ollama.types import ChatMessage
    
    Message = Union[ChatCompletionMessageParam, ChatMessage, Dict[str, str]]
except ImportError:
    Message = Dict[str, str]  # type: ignore

T = TypeVar('T', bound=BaseModel)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def get_llm_provider(
    provider: str,
    model: str,
    **kwargs: Any
) -> LLMProvider:
    """Factory function to get an LLM provider instance.
    
    Args:
        provider: Provider name ('openai', 'ollama', etc.)
        model: Model name/identifier for the provider
        **kwargs: Additional provider-specific arguments
        
    Returns:
        An instance of the requested LLM provider
        
    Raises:
        ValueError: If the provider is not supported
    """
    provider = provider.lower()
    
    if provider == 'openai':
        return OpenAIProvider(model=model, **kwargs)
    elif provider == 'ollama':
        return OllamaProvider(model=model, **kwargs)
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}. "
                         "Supported providers: 'openai', 'ollama'")

__all__ = [
    'LLMProvider',
    'OpenAIProvider',
    'OllamaProvider',
    'get_llm_provider',
    'Message',
    'T',
]
