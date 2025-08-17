"""Integration test for MathAgent using AgenticEngineer with Ollama provider."""

import asyncio
import os
from typing import Dict, Any, List

import pytest

from pprint import pprint

from agentic_engineer.core import AgenticEngineer
from agentic_engineer.models import AgentConfig, LLMConfig, Tool

# Math operation functions
def _convert_to_float(value: Any) -> float:
    """Safely convert a value to float, handling strings and numeric types."""
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).strip())
    except (ValueError, TypeError) as e:
        raise ValueError(f"Could not convert value to number: {value}") from e

def add(a: Any, b: Any) -> float:
    """Add two numbers."""
    return _convert_to_float(a) + _convert_to_float(b)

def subtract(a: Any, b: Any) -> float:
    """Subtract b from a."""
    return _convert_to_float(a) - _convert_to_float(b)

def multiply(a: Any, b: Any) -> float:
    """Multiply two numbers."""
    return _convert_to_float(a) * _convert_to_float(b)

def divide(a: Any, b: Any) -> float:
    """Divide a by b."""
    b_float = _convert_to_float(b)
    if b_float == 0:
        raise ValueError("Cannot divide by zero")
    return _convert_to_float(a) / b_float

# Test data
MATH_TOOLS = [
    Tool(
        name="add",
        function=add,
        description="Add two numbers together",
        parameters={
            "a": {"type": "number", "description": "First number"},
            "b": {"type": "number", "description": "Second number"}
        }
    ),
    Tool(
        name="subtract",
        function=subtract,
        description="Subtract b from a",
        parameters={
            "a": {"type": "number", "description": "Number to subtract from"},
            "b": {"type": "number", "description": "Number to subtract"}
        }
    ),
    Tool(
        name="multiply",
        function=multiply,
        description="Multiply two numbers",
        parameters={
            "a": {"type": "number", "description": "First number"},
            "b": {"type": "number", "description": "Second number"}
        }
    ),
    Tool(
        name="divide",
        function=divide,
        description="Divide a by b",
        parameters={
            "a": {"type": "number", "description": "Numerator"},
            "b": {"type": "number", "description": "Denominator (non-zero)"}
        }
    )
]

@pytest.fixture
def math_agent_config() -> AgentConfig:
    """Create a test configuration for the math agent."""
    return AgentConfig(
        name="MathAgent",
        description="A specialized AI agent for performing mathematical calculations.", # Concise role description
        system_prompt="You are MathAgent. Your primary function is to perform arithmetic operations such as addition, subtraction, multiplication, and division based on user requests. Interpret natural language queries to identify the numbers and the operation required. Respond with the calculation and the result.", # Detailed instructions
        llm=LLMConfig(
            provider="ollama",
            model=os.getenv("TEST_OLLAMA_MODEL", "gpt-oss:20b"),
            # temperature=0.2 # Example: You can set LLM-specific options here
        ),
        tools=MATH_TOOLS,
        child_agents=[],
        version="1.0.1", # Incremented version due to significant change
        auto_update_description=True, # Allows description to be appended with tool/agent info
        max_memory_size=1000,
        debug=True,
    )

@pytest.mark.asyncio
async def test_math_agent_integration(math_agent_config: AgentConfig):
    """Test the full integration of MathAgent using AgenticEngineer."""
    # Create the agent
    agent = AgenticEngineer(config=math_agent_config)
    
    # Test basic and progressively more complex math operations
    test_cases = [
        # Basic single operations
        # ("What is 42 + 7?", "49"),
        # ("Calculate 100 - 42", "58"),
        # ("Multiply 6 by 7", "42"),
        # ("Divide 100 by 4", "25"),

        # Multi-step and decomposition cases
        ("What is (5 * 2) + (5 * 2)?", "20"),                 # two tool calls then aggregation
        ("What is 1 + 1 + 1 + 1?", "4"),                      # repeated addition / chaining
        ("What is (3 + 5) * (2 + 4)?", "48"),                 # nested parentheses
        ("Compute (100 - 42) / (3 + 2)", "11.6"),             # division after subtraction and addition
        ("What is 2 * (3 + 4) + 10 / (1 + 1)?", "19"),        # mix of mult and division with parentheses
        ("Evaluate 12 * 12 - 100 / 4", "119"),                # larger numbers; subtraction after mult/div
    ]
    
    for query, expected in test_cases:
        response = await agent.process_query(query)
        assert expected in response, f"Expected {expected} in response to '{query}', got: {response}"
    
    # Test that the agent remembers context
    response1 = await agent.process_query("What is 10 + 10?")
    assert "20" in response1
    
    response2 = await agent.process_query("Now add 5 to that")
    assert "25" in response2  # Should remember the previous result was 20

async def interactive_demo():
    """Run an interactive demo of the MathAgent."""
    config = AgentConfig(
        name="MathAgent",
        description="A specialized AI agent for performing mathematical calculations.", # Concise role description
        system_prompt="You are MathAgent. Your primary function is to perform arithmetic operations such as addition, subtraction, multiplication, and division based on user requests. Interpret natural language queries to identify the numbers and the operation required. Respond with the calculation and the result.", # Detailed instructions
        llm=LLMConfig(
            provider="ollama",
            model=os.getenv("TEST_OLLAMA_MODEL", "gpt-oss:20b"),
            # temperature=0.2 # Example: You can set LLM-specific options here
        ),
        tools=MATH_TOOLS,
        child_agents=[],
        version="1.0.1", # Incremented version due to significant change
        auto_update_description=True, # Allows description to be appended with tool/agent info
        max_memory_size=1000,
        debug=True,
    )
    
    print("Initializing MathAgent...")
    agent = AgenticEngineer(config=config)
    print(f"{agent.name} ready! Type 'exit' to quit.")
    print("Available operations: add, subtract, multiply, divide")
    print("Example: 'What is 5 + 3?' or 'Multiply 6 by 7'\n")

    # Get agent status
    # pprint(agent.get_status()) 


    while True:
        try:
            query = input("\nYou: ").strip()
            if query.lower() in ('exit', 'quit', 'q'):
                print("Goodbye!")
                break
                
            if query:
                print("\nThinking...")
                response = await agent.process_query(query)
                print(f"\n{agent.name}: {response}")
                
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"\nError: {e}")

if __name__ == "__main__":
    # asyncio.run(interactive_demo())
    asyncio.run(test_math_agent_integration(math_agent_config))
