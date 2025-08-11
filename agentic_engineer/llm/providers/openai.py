"""OpenAI LLM provider implementation."""
import json
import logging
from typing import Any, Callable, Dict, List, Optional, Type, TypeVar, cast

import openai
from openai import OpenAI
from pydantic import BaseModel
import inspect



from ..base import LLMProvider
from ...models import Tool

logger = logging.getLogger(__name__)

T = TypeVar('T', bound=BaseModel)

class OpenAIProvider(LLMProvider):
    """LLM provider for OpenAI models."""
    
    def __init__(self, model: str, api_key: Optional[str] = None, tools: list[Callable[..., Any]] = [], **kwargs):
        """Initialize the OpenAI provider.
        
        Args:
            model: Model name (e.g., 'gpt-4')
            api_key: OpenAI API key. If None, will use OPENAI_API_KEY env var
            tools: List of callable tools to make available
            **kwargs: Additional OpenAI client options
        """
        self.model = model
        self.client = OpenAI(api_key=api_key, **kwargs)
        self._tools = []
        self.func_map = {}
        self.update_tools(tools)
        
    def update_tools(self, tools: List[Tool]):
        """
        Update the tools available to this provider, converting them to the format
        OpenAI's API expects.

        Args:
            tools: A list of Tool objects.
        """
        self._tools = []
        self.func_map = {}

        # Type mapping from Python types to JSON schema types
        type_mapping = {
            int: "integer",
            float: "number",
            str: "string",
            bool: "boolean",
            list: "array",
            dict: "object",
        }

        for tool in tools:
            if not callable(tool.function):
                logger.warning(f"Skipping non-callable tool: {tool.name}")
                continue

            try:
                sig = inspect.signature(tool.function)
                parameters = {
                    "type": "object",
                    "properties": {},
                    "required": [],
                }
                
                for name, param in sig.parameters.items():
                    # Default to string if type hint is missing or not in map
                    param_type = type_mapping.get(param.annotation, "string") 
                    parameters["properties"][name] = {"type": param_type}
                    if param.default is inspect.Parameter.empty:
                        parameters["required"].append(name)

                openai_tool_schema = {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": parameters,
                    },
                }
                
                self._tools.append(openai_tool_schema)
                self.func_map[tool.name] = tool.function
                logger.debug(f"Added tool: {tool.name}")

            except Exception as e:
                logger.error(f"Failed to add tool {tool.name}: {e}")
        
        logger.info(f"Updated tools: {list(self.func_map.keys())}")
        
    # def update_tools(self, tools: List[Callable[..., Any]]) -> None:
    #     """Update the tools available to this provider.
        
    #     Args:
    #         tools: List of callable tools to make available
    #     """
    #     self._tools = []
    #     self.func_map = {}
        
    #     for func in tools:
    #         if not callable(func):
    #             logger.warning(f"Skipping non-callable tool: {func}")
    #             continue
                
    #         try:
    #             model = self.create_schema_for_fn(func)
    #             tool = openai.pydantic_function_tool(model)
    #             self._tools.append(tool)
    #             self.func_map[model.__name__] = func
    #             logger.debug(f"Added tool: {func.__name__}")
    #         except Exception as e:
    #             logger.error(f"Failed to add tool {getattr(func, '__name__', 'unnamed')}: {e}")
        
    #     logger.info(f"Updated tools: {list(self.func_map.keys())}")
    
    # def create_schema_for_fn(self, fn: Callable) -> Type[BaseModel]:
    #     sig = inspect.signature(fn)
    #     fields = {
    #         name: (param.annotation, ...)
    #         for name, param in sig.parameters.items()
    #     }
    #     return create_model(fn.__name__, **fields)
    
    async def chat_structured(
        self,
        messages: List[Dict[str, str]],
        response_schema: Type[T],
        **kwargs
    ) -> T:
        """Get a structured response from the OpenAI model."""
        try:
            # Use the beta parse method which accepts Pydantic models directly
            resp = self.client.beta.chat.completions.parse(
                model=self.model,
                messages=messages,
                response_format=response_schema,
                **kwargs
            )
            return resp.choices[0].message.parsed
        except Exception as e:
            logger.error(f"OpenAI API error: {e}")
            raise
    
    async def chat_with_tools(
        self,
        messages: List[Dict[str, str]],
        **kwargs
    ) -> Any:
        """Chat with the OpenAI model, allowing it to call tools."""
        try:
            # Make the API call
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=self._tools,
            )
            call = resp.choices[0].message.tool_calls[0]
            args = json.loads(call.function.arguments)
            result = self.func_map[call.function.name](**args)
            return result
            
        except Exception as e:
            logger.error(f"OpenAI tool call error: {e}")
            raise
    
    async def generate_embeddings(
        self,
        texts: List[str],
        model: str = "text-embedding-3-small",
        **kwargs
    ) -> List[List[float]]:
        """Generate embeddings using OpenAI's API."""
        try:
            response = self.client.embeddings.create(
                input=texts,
                model=model,
                **kwargs
            )
            return [item.embedding for item in response.data]
        except Exception as e:
            logger.error(f"OpenAI embeddings error: {e}")
            raise
