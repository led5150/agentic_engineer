"""Tests for LLM provider implementations."""
import asyncio
import json
import logging
import os
import pytest
from typing import Any, Dict, List, Type, TypeVar
import pandas as pd
from pydantic import BaseModel

# Import the LLM providers
from agentic_engineer.llm import get_llm_provider

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Test models - can be overridden with environment variables
TEST_OLLAMA_MODEL = os.getenv("TEST_OLLAMA_MODEL", "llama3.2:latest")
TEST_OPENAI_MODEL = os.getenv("TEST_OPENAI_MODEL", "gpt-4o-mini")

# Skip OpenAI tests if no API key is set
if not os.getenv("OPENAI_API_KEY"):
    logger.warning("OPENAI_API_KEY not set, skipping OpenAI tests")
    OPENAI_AVAILABLE = False
else:
    OPENAI_AVAILABLE = True

# Test models
class Sentiment(BaseModel):
    sentiment: str
    confidence: float = 1.0

# Test tools
def add(a: int, b: int) -> int:
    """Add two numbers together."""
    return int(a) + int(b)

def sub(a: int, b: int) -> int:
    """Subtract b from a."""
    return int(a) - int(b)

def sum_all_numerical_df_columns(file_path: str) -> pd.DataFrame:
    df = pd.read_csv(file_path)
    cols = df.select_dtypes(include=["int", "float"])
    # For each column, sum the values, return a dataframe with the sums
    return cols.sum().to_frame()

# Fixtures
@pytest.fixture(scope="module")
def ollama_provider():
    return get_llm_provider("ollama", TEST_OLLAMA_MODEL)

@pytest.fixture(scope="module")
def openai_provider():
    if not OPENAI_AVAILABLE:
        pytest.skip("OpenAI API key not available")
    return get_llm_provider("openai", TEST_OPENAI_MODEL)

# Test cases
async def test_ollama_structured(ollama_provider):
    """Test structured output with Ollama."""
    messages = [
        {"role": "user", "content": "What is the sentiment of 'I love sunny days'?"}
    ]
    
    response = await ollama_provider.chat_structured(
        messages=messages,
        response_schema=Sentiment
    )
    
    assert isinstance(response, Sentiment)
    assert isinstance(response.sentiment, str)
    assert 0 <= response.confidence <= 1.0
    logger.info(f"Ollama structured response: {response}")

@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="OpenAI API key not available")
async def test_openai_structured(openai_provider):
    """Test structured output with OpenAI."""
    messages = [
        {"role": "user", "content": "What is the sentiment of 'I love sunny days'?"}
    ]
    
    response = await openai_provider.chat_structured(
        messages=messages,
        response_schema=Sentiment
    )
    
    assert isinstance(response, Sentiment)
    assert isinstance(response.sentiment, str)
    assert 0 <= response.confidence <= 1.0
    logger.info(f"OpenAI structured response: {response}")

async def test_ollama_tools(ollama_provider):
    """Test tool calling with Ollama."""
    messages = [
        {"role": "user", "content": "What is 42 + 7?"}
    ]
    
    result = await ollama_provider.chat_with_tools(
        messages=messages,
    )
    
    # Convert result to int if it's a string
    if isinstance(result, str):
        try:
            result = int(result.strip())
        except (ValueError, TypeError) as e:
            logger.error(f"Failed to convert result to int: {result}")
            raise AssertionError(f"Expected numeric result, got: {result}") from e
    
    assert isinstance(result, int), f"Expected int, got {type(result).__name__}"
    assert result == 49, f"Expected 49, got {result}"
    logger.info(f"Ollama tool result: {result} ({type(result).__name__})")

    messages = [
        {"role": "user", "content": "What is the sum of all numerical columns in this dataframe? /Users/matthewchamplin/Documents/Tufts_CS/cs119/hw/ex7/stock_data/AAPL_combined.csv"}
    ]
    
    result = await ollama_provider.chat_with_tools(
        messages=messages,
    )
    
    assert isinstance(result, pd.DataFrame), f"Expected pd.DataFrame, got {type(result).__name__}"

    logger.info(f"Ollama tool result: {result} ({type(result).__name__})")

@pytest.mark.skipif(not OPENAI_AVAILABLE, reason="OpenAI API key not available")
async def test_openai_tools(openai_provider):
    """Test tool calling with OpenAI."""
    messages = [
        {"role": "user", "content": "What is 42 + 7?"}
    ]
    
    result = await openai_provider.chat_with_tools(
        messages=messages,
    )
    
    # Convert result to int if it's a string
    if isinstance(result, str):
        try:
            result = int(result.strip())
        except (ValueError, TypeError) as e:
            logger.error(f"Failed to convert result to int: {result}")
            raise AssertionError(f"Expected numeric result, got: {result}") from e
    
    assert isinstance(result, int), f"Expected int, got {type(result).__name__}"
    assert result == 49, f"Expected 49, got {result}"
    logger.info(f"OpenAI tool result: {result} ({type(result).__name__})")

    messages = [
        {"role": "user", "content": "What is 42 - 7?"}
    ]
    
    result = await openai_provider.chat_with_tools(
        messages=messages,
    )
    
    assert isinstance(result, int), f"Expected int, got {type(result).__name__}"
    assert result == 35, f"Expected 35, got {result}"
    logger.info(f"OpenAI tool result: {result} ({type(result).__name__})")

    messages = [
        {"role": "user", "content": "What is the sum of all numerical columns in this dataframe? /Users/matthewchamplin/Documents/Tufts_CS/cs119/hw/ex7/stock_data/AAPL_combined.csv"}
    ]
    
    result = await openai_provider.chat_with_tools(
        messages=messages,
    )
    
    assert isinstance(result, pd.DataFrame), f"Expected pd.DataFrame, got {type(result).__name__}"

    logger.info(f"OpenAI tool result: {result} ({type(result).__name__})")

# Run tests with: pytest -v tests/test_llm_providers.py -s
if __name__ == "__main__":
    import asyncio
    
    async def run_tests():
        # Test Ollama provider
        try:
            ollama = get_llm_provider("ollama", TEST_OLLAMA_MODEL, tools=[add, sub, sum_all_numerical_df_columns])
            print("\n=== Testing Ollama ===")
            await test_ollama_structured(ollama)
            await test_ollama_tools(ollama)
        except Exception as e:
            print(f"Ollama test failed: {e}")
        
        # Test OpenAI provider if available
        if OPENAI_AVAILABLE:
            try:
                openai = get_llm_provider("openai", TEST_OPENAI_MODEL, tools=[add, sub, sum_all_numerical_df_columns])
                print("\n=== Testing OpenAI ===")
                await test_openai_structured(openai)
                await test_openai_tools(openai)
            except Exception as e:
                print(f"OpenAI test failed: {e}")
                raise
    
    asyncio.run(run_tests())
