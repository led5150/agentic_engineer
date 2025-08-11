# Agentic Engineer

A hierarchical agent system where specialized AI agents collaborate to solve complex engineering problems through delegation and composition.

## Features

- **Hierarchical Agent System**: Organize agents in a tree/graph structure
- **Modular Design**: Each agent is self-contained with specific capabilities
- **Dynamic Delegation**: Agents can delegate tasks to specialized child agents
- **Self-Improving**: Agents can update their own descriptions and capabilities
- **Extensible**: Easily add new agents and tools

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/agentic-engineer.git
   cd agentic-engineer
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install the package in development mode:
   ```bash
   pip install -e .[dev]
   ```

## Quick Start

```python
from agentic_engineer.core import AgenticEngineer
from agentic_engineer.models import AgentConfig, Tool

def greet(name: str) -> str:
    return f"Hello, {name}! I'm an agentic engineer!"

# Create a tool
greeting_tool = Tool(
    name="greet",
    function=greet,
    description="Greet someone by name",
    parameters={"name": "The name of the person to greet"}
)

# Configure and create the agent
config = AgentConfig(
    name="Greeting Agent",
    description="An agent that can greet people",
    tools=[greeting_tool],
)
agent = AgenticEngineer(config)

# Use the agent
response = agent.process_query("Greet Alice")
print(response)  # Output: Hello, Alice! I'm an agentic engineer!
```

## Project Structure

```
agentic_engineer/
├── __init__.py           # Package initialization
├── core/                 # Core agent functionality
│   └── __init__.py       # AgenticEngineer base class
├── models/               # Data models and types
│   └── __init__.py       # Model definitions
examples/               # Example usage
└── tests/                # Unit tests
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
