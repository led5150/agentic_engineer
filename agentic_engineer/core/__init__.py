"""Core functionality for the Agentic Engineer system."""

import logging
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Type, Union, TypeVar
from uuid import UUID, uuid4
from pydantic import BaseModel

from ..llm.base import LLMProvider
from ..llm.providers.ollama import OllamaProvider
from ..llm.providers.openai import OpenAIProvider
from ..llm import get_llm_provider
from ..models import (
    AgentConfig,
    AgentID,
    AgentMemory,
    AgentReference,
    AgentState,
    LLMConfig,
    Tool,
    ToolFunction,
)

# Set up logging
logger = logging.getLogger(__name__)

T = TypeVar('T')

class AgenticEngineer:
    """Base class for all agentic engineers.
    
    This class provides the core functionality for agents, including tool execution,
    child agent delegation, and memory management.
    """
    
    def __init__(self, config: AgentConfig):
        """Initialize the agent with the given configuration."""
        self.config = config
        self.agent_id: AgentID = str(uuid4())
        self.name: str = config.name
        # Initialize description from config, or a default. It will be further populated by _update_self_description
        self.description: str = config.description or f"{config.name} - An AI assistant."
        self.version: str = config.version
        self.auto_update_description: bool = config.auto_update_description
        
        # Initialize memory
        self.memory: AgentMemory = AgentMemory()
        self.state: AgentState = AgentState.IDLE
        
        # Initialize tools and capabilities
        self._tools: Dict[str, Tool] = {}
        self._capabilities: List[str] = []
        
        # Initialize child agents
        self._child_agents: Dict[AgentID, AgentReference] = {}
        
        # Initialize LLM provider
        self.llm_provider = self._init_llm_provider(config.llm)

        # System prompt will be built by _update_self_description
        self.system_prompt: str = ""
        
        # Add tools and child agents from config - add_tool/add_child_agent will call _update_self_description
        if config.tools:
            for tool in config.tools:
                self.add_tool(tool) # This will trigger updates
        
        if config.child_agents:
            for agent_ref in config.child_agents:
                self.add_child_agent(agent_ref) # This will trigger updates

        # Ensure description and system prompt are built correctly, even if no tools/agents in config
        # This also ensures _update_llm_tools is called after the initial setup.
        self._update_self_description()
        self._update_llm_tools() # Ensure LLM tools are synced after all initial setup
        
        # Update self-description if auto-update is enabled
        if self.auto_update_description:
            self._update_self_description()
        self._update_llm_tools()
    
    def _init_llm_provider(self, llm_config: LLMConfig) -> LLMProvider:
        """Initialize the LLM provider from config."""
        try:
            # Convert LLMConfig to dict, handling tools separately
            llm_kwargs = llm_config.to_dict()
            # Remove provider from kwargs since we're passing it explicitly
            llm_kwargs.pop('provider', None)
            llm_kwargs['tools'] = llm_config.tools  # Add tools directly
            
            # Initialize the provider
            return get_llm_provider(
                provider=llm_config.provider,
                **{k: v for k, v in llm_kwargs.items() if v is not None}
            )
        except Exception as e:
            logger.error(f"Failed to initialize LLM provider: {e}")
            raise
    
    def _update_capabilities(self) -> None:
        """Update the agent's capabilities based on available tools and child agents."""
        self._capabilities = list(self._tools.keys()) + [
            f"delegate_to_{agent.name.lower().replace(' ', '_')}" 
            for agent in self._child_agents.values()
        ]
    
    def _update_llm_tools(self) -> None:
        """Update the LLM provider with current tools."""
        if hasattr(self, 'llm_provider') and self.llm_provider:
            tools_to_pass: List[Any]
            if isinstance(self.llm_provider, OpenAIProvider):
                tools_to_pass = list(self._tools.values())  # Pass Tool model instances
            elif isinstance(self.llm_provider, OllamaProvider):
                tools_to_pass = [tool.function for tool in self._tools.values()]  # Pass raw function objects
            else:
                # Default or raise error for unknown provider type
                logger.warning(f"Unknown LLM provider type: {type(self.llm_provider)}. Passing raw functions by default.")
                tools_to_pass = [tool.function for tool in self._tools.values()]
            self.llm_provider.update_tools(tools_to_pass)
    
    async def process_query(self, query: str, **context: Any) -> str:
        """Process an incoming query.
        
        This is the main entry point for interacting with the agent.
        
        Args:
            query: The user's query
            **context: Additional context for processing the query
            
        Returns:
            The agent's response
        """
        try:
            self.state = AgentState.PROCESSING
            self.memory.add_message(role="user", content=query, **context)
            
            # First, try to handle the query with local tools
            response = await self._handle_with_tools(query, **context)
            if response is not None:
                print("Agent handled query with local tools.\n")
                # Add response to chat history
                self.memory.add_message(role="assistant", content=response)
                return response
                
            # If no local tools can handle it, try delegating to child agents
            response = await self._delegate_to_child(query, **context)
            if response is not None:
                print("Agent delegated query to child agent.\n")
                # Add response to chat history
                self.memory.add_message(role="assistant", content=response)
                return response
                
            # If no child agent can handle it, use default response
            response = await self._default_response(query, **context)
            print("Agent used default response.\n")
            self.memory.add_message(role="assistant", content=response)
            return response
            
        except Exception as e:
            self.state = AgentState.ERROR
            self.memory.add_message(role="system", content=f"Error: {str(e)}")
            return f"An error occurred while processing your request: {str(e)}"
            
        finally:
            self.state = AgentState.IDLE
    
    async def _handle_with_tools(self, query: str, **context: Any) -> Optional[str]:
        """Attempt to handle the query using local tools with LLM assistance.
        
        Args:
            query: The user's query
            **context: Additional context for processing the query
            
        Returns:
            The tool's response if a tool can handle the query, None otherwise
        """
        if not self._tools:
            return None
            
        try:
            # Prepare messages with system prompt, chat history, and current query
            messages = [
                {"role": "system", "content": self.system_prompt},
                *self.memory.get_recent_messages(limit=5),  # Use recent messages for context
            ]

            # Let the LLM decide which tool to use and with what parameters
            response = await self.llm_provider.chat_with_tools(
                messages=messages,
                multi_step=True,
                max_steps=8,
                debug=self.config.debug,
                # Ensure deterministic bare-value outputs when tools run
                prefer_last_tool_result=True,
                tool_results_as_text=True,
                # options={"temperature": 0.2}  # Lower temperature for more deterministic behavior
            )
            
            # If response is a tool call result, return it directly
            if isinstance(response, (int, float, str, bool)):
                return str(response)
                
            return None
            
        except Exception as e:
            logger.error(f"Error in tool handling: {e}", exc_info=True)
            return None
    
    async def _delegate_to_child(self, query: str, **context: Any) -> Optional[str]:
        """Delegate the query to a child agent.
        
        Returns:
            The child agent's response if delegation is successful, None otherwise
        """
        # TODO: Implement child agent selection and delegation logic
        # This would involve:
        # 1. Determining which child agent (if any) should handle the query
        # 2. Formatting the query for the child agent
        # 3. Forwarding the query and collecting the response
        # 4. Formatting and returning the response
        return None
    
    async def _default_response(self, query: str, **context: Any) -> str:
        """Generate a model-explained default response when no tools or child agents can handle the query."""
        # Define a minimal structured schema for the explanation
        class DefaultExplain(BaseModel):
            explanation: str

        tool_names = list(self._tools.keys())
        tools_str = ", ".join(tool_names) if tool_names else "none"

        # Build a short instruction asking the model to explain why it cannot answer
        system = (
            f"{self.system_prompt}\n\n"
            "You could not fulfill the last user request using your available tools. "
            "Explain succinctly and factually why, based on your capabilities and the user's query. "
            "Then suggest how the user could rephrase the request to fit your available tools. Be concise."
        )

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": (
                f"User query you could not complete: {query}\n"
                f"Your available tools: {tools_str}"
            )},
        ]

        try:
            parsed = await self.llm_provider.chat_structured(
                messages=messages,
                response_schema=DefaultExplain,
            )
            explanation = parsed.explanation.strip()
        except Exception:
            # Fallback to a concise static message if the model call fails
            explanation = (
                f"I'm {self.name}. I wasn't able to fulfill that request with my current tools. "
                "Please adjust your request to use my available operations."
            )

        return (
            f"{explanation}\n"
            f"I can help with the following tools: {tools_str}"
        )
    
    def add_tool(self, tool: Tool) -> None:
        """Add a new tool to the agent, update description, system prompt, and LLM provider."""
        if tool.name in self._tools:
            logger.warning(f"Tool '{tool.name}' already exists. Overwriting.")
        self._tools[tool.name] = tool
        # _update_self_description will handle capabilities and system prompt regeneration
        self._update_self_description()
        # Ensure LLM provider is aware of the new toolset
        self._update_llm_tools()
    
    def add_child_agent(self, agent_ref: AgentReference) -> None:
        """Add a new child agent and update description and system prompt."""
        if agent_ref.agent_id in self._child_agents:
            logger.warning(f"Child agent '{agent_ref.name}' (ID: {agent_ref.agent_id}) already exists. Overwriting.")
        self._child_agents[agent_ref.agent_id] = agent_ref
        # _update_self_description will handle capabilities and system prompt regeneration
        self._update_self_description()
    
    def create_system_prompt(self) -> str:
        """
        Create a system prompt combining the agent's core identity, configured system prompt,
        its description (which may include auto-generated tool/child agent info),
        and a summary of capabilities and tools.
        """
        prompt_parts = []

        # 1. Core Identity and Configured System Prompt (if any)
        base_identity = f"You are {self.name} ({self.version})."
        if self.config.system_prompt:
            # Ensure the configured system prompt is distinct and primary if provided.
            prompt_parts.append(f"{self.config.system_prompt.strip()}")
            prompt_parts.append(f"Your role and identity: {base_identity} {self.description.strip()}")
        else:
            prompt_parts.append(f"{base_identity} Your role is: {self.description.strip()}")

        # 2. General Capabilities (derived from tool names and child agent names)
        if self._capabilities:
            capabilities_str = ", ".join(self._capabilities)
            prompt_parts.append(f"Your general capabilities include: {capabilities_str}.")
        
        # 3. Specific Tool Information
        if self._tools:
            tool_details = []
            for tool_name, tool_obj in self._tools.items():
                tool_details.append(f"- Tool Name: {tool_name}, Description: {tool_obj.description}")
            tools_summary = "\n".join(tool_details)
            prompt_parts.append(
                "You have access to the following specific tools. Use them when appropriate to solve tasks or answer questions:\n"
                f"{tools_summary}"
            )
            # Multi-step tool-chaining policy (concise)
            prompt_parts.append(
                "Tool-use policy: You may call tools multiple times in sequence to solve a task. After each tool result, decide if another call is needed. When the task is solved, provide only the final answer (do not expose internal tool-call steps). If the input has more operands than a tool supports, decompose into smaller steps (e.g., chain 'add' or rewrite as multiplication when mathematically sound)."
            )
        else:
            prompt_parts.append("You currently have no specific tools assigned.")
        
        return "\n\n".join(filter(None, prompt_parts))
    
    def _update_self_description(self) -> None:
        """
        Update the agent's self.description based on its configuration and
        current capabilities (tools and child agents), if auto_update_description is True.
        Then, it always updates self._capabilities and regenerates self.system_prompt.
        """
        try:
            current_description_parts = [self.config.description] # Start with the base description from config

            if self.auto_update_description:
                if self._tools:
                    tool_descs = ", ".join([f"{name} (desc: {tool.description})"
                                          for name, tool in self._tools.items()])
                    current_description_parts.append(f"Can use tools: {tool_descs}")
                
                if self._child_agents:
                    # Assuming self._child_agents.values() are AgentReference-like objects with name and description
                    child_agent_descs = ", ".join([f"{agent.name} (role: {agent.description})"
                                                 for agent in self._child_agents.values()])
                    if child_agent_descs:
                        current_description_parts.append(f"Can delegate to: {child_agent_descs}")
            
            self.description = ". ".join(filter(None, current_description_parts)) + ("." if current_description_parts else "")

            # Always update capabilities and then the system prompt
            self._update_capabilities() 
            self.system_prompt = self.create_system_prompt()
            logger.debug(f"Agent {self.name}: Updated description to: '{self.description}'")
            logger.debug(f"Agent {self.name}: Updated system prompt to: '{self.system_prompt}'")
            
        except Exception as e:
            logger.error(f"Error in _update_self_description for agent {self.name}: {e}", exc_info=True)
            # Fallback description
            self.description = self.config.description or f"{self.name} - An AI assistant."
            # Attempt to still build a basic system prompt
            self._update_capabilities()
            self.system_prompt = self.create_system_prompt()
    
    def get_status(self) -> Dict[str, Any]:
        """Get the current status of the agent.
        
        Returns:
            A dictionary containing the agent's current status including ID, name, state,
            version, capabilities, tool count, child agent count, and memory usage.
        """
        return {
            "agent_id": str(self.agent_id),
            "name": self.name,
            "state": self.state.name,
            "description": self.description,
            "system_prompt": self.system_prompt,
            "version": self.version,
            "capabilities": self._capabilities,
            "tool_count": len(self._tools),
            "child_agent_count": len(self._child_agents),
            "memory_usage": len(self.memory.chat_history),
        }
