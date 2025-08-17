"""Data models for the Agentic Engineer system."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto
from typing import Any, Callable, Dict, List, Optional, TypeVar, Union
from uuid import UUID, uuid4

# Type aliases
AgentID = Union[UUID, str]
ToolFunction = Callable[..., Any]

class AgentState(Enum):
    """Represents the current state of an agent."""
    IDLE = auto()
    PROCESSING = auto()
    ERROR = auto()
    UPDATING = auto()

@dataclass
class Tool:
    """Represents a tool that an agent can use."""
    name: str
    function: ToolFunction
    description: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    
    def __call__(self, *args, **kwargs):
        return self.function(*args, **kwargs)

@dataclass
class AgentReference:
    """Reference to a child agent."""
    agent_id: AgentID
    name: str
    description: str
    capabilities: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class AgentMemory:
    """Manages an agent's memory and context."""
    chat_history: List[Dict[str, Any]] = field(default_factory=list)
    context: Dict[str, Any] = field(default_factory=dict)
    
    def add_message(self, role: str, content: str) -> None:
        """Add a message to the chat history."""
        self.chat_history.append({
            "role": role,
            "content": content,
        })
    
    def get_recent_messages(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get the most recent messages from chat history."""
        return self.chat_history[-limit:]

    # TODO: Add more memory management features
    #   - Ability to search through chat history to find relevant messages
    #   - Ability to save previous solutions to common/similar user queries for quick re-use/reference
    

@dataclass
class LLMConfig:
    """Configuration for an LLM provider.
    
    Attributes:
        provider: The LLM provider (e.g., 'openai', 'ollama')
        model: The model name/identifier for the provider
        api_key: Optional API key (if required by the provider)
        base_url: Optional base URL for self-hosted providers
        temperature: Sampling temperature (0.0 to 1.0)
        max_tokens: Maximum number of tokens to generate
        tools: List of callable tools to make available to the LLM
    """
    provider: str
    model: str
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    # temperature: float = 0.7
    max_tokens: Optional[int] = None
    tools: List[Callable[..., Any]] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert the config to a dictionary, excluding None values."""
        return {
            k: v for k, v in {
                'provider': self.provider,
                'model': self.model,
                'api_key': self.api_key,
                'base_url': self.base_url,
                # 'temperature': self.temperature,
                'max_tokens': self.max_tokens,
                'tools': self.tools
            }.items() if v is not None
        }

@dataclass
class AgentConfig:
    """Configuration for an AgenticEngineer instance.
    
    Attributes:
        name: The name of the agent
        description: A description of the agent's purpose and capabilities
        llm: Configuration for the LLM provider
        tools: List of tools available to the agent
        child_agents: List of child agents this agent can delegate to
        version: Version string for the agent
        auto_update_description: Whether to automatically update the agent's description
        max_memory_size: Maximum number of messages to retain in memory
        system_prompt: Optional system prompt to guide the agent's behavior. If None, 
                     a default prompt will be generated from the description.
        debug: Enable verbose debug tracing (tool calls, arguments, results).
    """
    name: str
    description: str
    llm: LLMConfig
    tools: List[Tool] = field(default_factory=list)
    child_agents: List[AgentReference] = field(default_factory=list)
    version: str = "0.1.0"
    auto_update_description: bool = True
    max_memory_size: int = 1000
    system_prompt: Optional[str] = None  # Maximum number of messages to retain
    debug: bool = False
    
    def update_llm_tools(self, tools: List[Callable[..., Any]]) -> None:
        """Update the LLM's available tools.
        
        Args:
            tools: New list of callable tools to make available to the LLM
        """
        self.llm.tools = tools
    
    def add_llm_tool(self, tool: Callable[..., Any]) -> None:
        """Add a single tool to the LLM's available tools.
        
        Args:
            tool: A callable tool to add
        """
        if tool not in self.llm.tools:
            self.llm.tools.append(tool)
    
    def remove_llm_tool(self, tool_name: str) -> bool:
        """Remove a tool from the LLM's available tools by name.
        
        Args:
            tool_name: Name of the tool to remove
            
        Returns:
            bool: True if tool was found and removed, False otherwise
        """
        initial_length = len(self.llm.tools)
        self.llm.tools = [t for t in self.llm.tools if t.__name__ != tool_name]
        return len(self.llm.tools) < initial_length
