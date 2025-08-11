"""Configuration and fixtures for tests."""
import os
import pytest
import asyncio
from typing import AsyncGenerator, Any, Dict

from agentic_engineer.llm import LLMProvider

# Configure logging for tests
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# This makes all tests in this directory use asyncio event loop
@pytest.fixture(scope="session")
def event_loop():
    """Create an instance of the default event loop for each test case."""
    policy = asyncio.get_event_loop_policy()
    loop = policy.new_event_loop()
    yield loop
    loop.close()

# Test configuration
@pytest.fixture(scope="session")
def test_config() -> Dict[str, Any]:
    """Return test configuration."""
    return {
        "ollama": {
            "model": os.getenv("TEST_OLLAMA_MODEL", "llama3.2:latest"),
            "base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        },
        "openai": {
            "model": os.getenv("TEST_OPENAI_MODEL", "gpt-4o-mini"),
            "api_key": os.getenv("OPENAI_API_KEY")
        }
    }

# Provider fixtures
@pytest.fixture(scope="session")
async def ollama_provider(test_config: Dict[str, Any]) -> AsyncGenerator[LLMProvider, None]:
    """Fixture for Ollama provider."""
    config = test_config["ollama"]
    provider = get_llm_provider(
        "ollama",
        config["model"],
        base_url=config["base_url"]
    )
    yield provider

@pytest.fixture(scope="session")
async def openai_provider(test_config: Dict[str, Any]) -> AsyncGenerator[LLMProvider, None]:
    """Fixture for OpenAI provider. Skips if no API key is available."""
    config = test_config["openai"]
    if not config["api_key"]:
        pytest.skip("OpenAI API key not available")
    
    provider = get_llm_provider(
        "openai",
        config["model"],
        api_key=config["api_key"]
    )
    yield provider

# Helper function to get provider (used in the test file)
def get_llm_provider(provider_name: str, model: str, **kwargs) -> LLMProvider:
    """Helper to get an LLM provider instance."""
    from agentic_engineer.llm import get_llm_provider as _get_llm_provider
    return _get_llm_provider(provider_name, model, **kwargs)
