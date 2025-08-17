"""Simple interactive test for MathAgent using Ollama provider.

This script demonstrates how to create a MathAgent with basic arithmetic tools
and interact with it in a loop.
"""
import os
import asyncio
import re
from typing import Dict, List, Any, Optional

from agentic_engineer.models import AgentConfig, LLMConfig, Tool
from agentic_engineer.llm.providers.ollama import OllamaProvider

def _convert_to_float(value: Any) -> float:
    """Safely convert a value to float, handling strings and numeric types."""
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).strip())
    except (ValueError, TypeError) as e:
        raise ValueError(f"Could not convert value to number: {value}") from e

# Math operation functions
def add(a: Any, b: Any) -> float:
    """Add two numbers.
    
    Args:
        a: First number (will be converted to float)
        b: Second number (will be converted to float)
        
    Returns:
        The sum of a and b as a float
        
    Raises:
        ValueError: If either a or b cannot be converted to a number
    """
    a_float = _convert_to_float(a)
    b_float = _convert_to_float(b)
    return a_float + b_float

def subtract(a: Any, b: Any) -> float:
    """Subtract b from a.
    
    Args:
        a: First number (will be converted to float)
        b: Number to subtract (will be converted to float)
        
    Returns:
        The result of a - b as a float
        
    Raises:
        ValueError: If either a or b cannot be converted to a number
    """
    a_float = _convert_to_float(a)
    b_float = _convert_to_float(b)
    return a_float - b_float

def multiply(a: Any, b: Any) -> float:
    """Multiply two numbers.
    
    Args:
        a: First number (will be converted to float)
        b: Second number (will be converted to float)
        
    Returns:
        The product of a and b as a float
        
    Raises:
        ValueError: If either a or b cannot be converted to a number
    """
    a_float = _convert_to_float(a)
    b_float = _convert_to_float(b)
    return a_float * b_float

def divide(a: Any, b: Any) -> float:
    """Divide a by b.
    
    Args:
        a: Numerator (will be converted to float)
        b: Denominator (will be converted to float, must not be zero)
        
    Returns:
        The result of a / b as a float
        
    Raises:
        ValueError: If b is zero or if either a or b cannot be converted to a number
    """
    a_float = _convert_to_float(a)
    b_float = _convert_to_float(b)
    
    if b_float == 0:
        raise ValueError("Cannot divide by zero")
        
    return a_float / b_float

def _is_math_query(query: str) -> bool:
    """Check if the query represents a simple math problem we support.

    Supports patterns like:
    - "5 + 3", "10-4", "6 * 7", "8/2"
    - "add 5 and 3", "subtract 10 from 42", "multiply 6 by 7", "divide 8 by 2"
    """
    if not query or not isinstance(query, str):
        return False

    q = query.lower()

    # Symbol-based arithmetic like 5 + 3, 10-4, 6*7, 8/2
    if re.search(r"\b\d+(?:\.\d+)?\s*[+\-*/]\s*\d+(?:\.\d+)?\b", q):
        return True

    # Keyword-based with at least two numbers present
    has_two_numbers = len(re.findall(r"\d+(?:\.\d+)?", q)) >= 2
    if has_two_numbers:
        if re.search(r"\b(add|plus|sum)\b", q):
             return True
        if re.search(r"\b(subtract|minus|difference)\b", q):
             return True
        if re.search(r"\b(multiply|times|product|multipl(?:y|ied))\b", q):
             return True
        if re.search(r"\b(divide|over|quotient|divid(?:e|ed))\b", q):
             return True

    return False

class MathAgent:
    """A simple math agent that can perform arithmetic operations."""
    
    def __init__(self, model: str):
        """Initialize the MathAgent with the specified model."""
        self.model = model
        self.tools = [add, subtract, multiply, divide]
        self.provider = OllamaProvider(model=model, tools=self.tools)
        self.chat_history: List[Dict[str, str]] = []
    
    async def process_query(self, query: str) -> str:
        """Process a math query and return the response."""
        try:
            # Validate the query is a supported math problem before calling the model
            if not _is_math_query(query):
                return (
                    "Invalid input. Please provide a math problem using add, subtract, "
                    "multiply, or divide with two numbers. Examples: '5 + 3', "
                    "'What is 10 minus 4?', 'Multiply 6 by 7', 'Divide 8 by 2'."
                )

            # Add user message to chat history
            self.chat_history.append({"role": "user", "content": query})
            
            # Get response from LLM with tool calling
            response = await self.provider.chat_with_tools(
                messages=self.chat_history,
                options={"temperature": 0.2}  # Lower temperature for more deterministic math
            )
            
            # Format the response
            if isinstance(response, (int, float)):
                response_str = f"The result is: {response}"
            else:
                response_str = str(response)
            
            # Add assistant response to chat history
            self.chat_history.append({"role": "assistant", "content": response_str})
            
            return response_str
            
        except Exception as e:
            error_msg = f"Error processing query: {str(e)}"
            self.chat_history.append({"role": "system", "content": error_msg})
            return error_msg

async def main():
    """Run the interactive MathAgent test."""
    # Get model from environment variable
    model = os.getenv("TEST_OLLAMA_MODEL", "gpt-oss:20b")
    
    print(f"Initializing MathAgent with model: {model}")
    print("Available tools: add, subtract, multiply, divide")
    print("Type 'exit' to quit\n")
    
    # Create and initialize the agent
    agent = MathAgent(model=model)
    
    # Interactive loop
    while True:
        try:
            # Get user input
            query = input("\nYou: ").strip()
            
            # Check for exit command
            if query.lower() in ('exit', 'quit', 'q'):
                print("Goodbye!")
                break
                
            # Process the query
            if query:
                print("\nThinking...")
                response = await agent.process_query(query)
                print(f"\nMathAgent: {response}")
                
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"\nError: {str(e)}")

if __name__ == "__main__":
    asyncio.run(main())
