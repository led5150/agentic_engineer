"""Basic example of creating and using an AgenticEngineer."""

import asyncio
from agentic_engineer.core import AgenticEngineer
from agentic_engineer.models import AgentConfig, Tool


def greet(name: str) -> str:
    """A simple greeting tool."""
    return f"Hello, {name}! I'm an agentic engineer!"


async def main():
    # Create a tool
    greeting_tool = Tool(
        name="greet",
        function=greet,
        description="Greet someone by name",
        parameters={
            "name": "The name of the person to greet",
            "aliases": ["hello", "hi"]  # Add some aliases for the tool
        }
    )
    
    # Configure the agent
    config = AgentConfig(
        name="Basic Agent",
        description="A simple agent that can greet people",
        tools=[greeting_tool],
    )
    
    # Create and use the agent
    agent = AgenticEngineer(config)
    
    # Print agent status
    print("Agent created!")
    print(f"Agent ID: {agent.agent_id}")
    print(f"Agent name: {agent.name}")
    print(f"Agent description: {agent.description}")
    print(f"Agent capabilities: {agent.get_status()['capabilities']}")
    
    # Test the greeting tool
    test_queries = [
        "greet Alice",
        "say hello to Bob",
        "hi there Charlie",
        "what's the weather like?"  # This one shouldn't match any tool
    ]
    
    for query in test_queries:
        print(f"\nQuery: {query}")
        try:
            response = await agent.process_query(query)
            print(f"Response: {response}")
        except Exception as e:
            print(f"Error processing query: {e}")


if __name__ == "__main__":
    asyncio.run(main())
