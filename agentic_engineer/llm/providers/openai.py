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
            # Backward-compatible behavior toggle
            multi_step: bool = kwargs.pop("multi_step", False)
            debug: bool = kwargs.pop("debug", False)

            def _dbg(*a: Any, **k: Any) -> None:
                if debug:
                    print("DEBUG[OpenAI]", *a)

            # Helper to filter kwargs to a function's signature
            def _filter_kwargs(fn: Callable[..., Any], raw: Dict[str, Any]) -> Dict[str, Any]:
                sig = inspect.signature(fn)
                return {k: v for k, v in (raw or {}).items() if k in sig.parameters}

            if not multi_step:
                # Original single-step behavior: execute first tool call and return its Python result
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=self._tools,
                )

                msg = resp.choices[0].message
                tool_calls = msg.tool_calls or []
                _dbg("single-step response msg content:", (msg.content or "").strip())
                if tool_calls:
                    _dbg(f"single-step tool_calls count: {len(tool_calls)}")
                else:
                    _dbg("single-step: no tool calls; returning assistant content")
                if not tool_calls:
                    # No tool called; return assistant content
                    return (msg.content or "").strip()

                call = tool_calls[0]
                name = call.function.name
                try:
                    args = json.loads(call.function.arguments or "{}")
                except Exception:
                    args = {}

                if name not in self.func_map:
                    raise ValueError(f"Unknown tool: {name}")
                fn = self.func_map[name]
                safe_args = _filter_kwargs(fn, args if isinstance(args, dict) else {})
                _dbg("single-step executing:", name, "args:", args if isinstance(args, dict) else {})
                result = fn(**safe_args)
                _dbg("single-step result:", result)
                return result

            # Multi-step loop: execute tool calls iteratively and provide results back
            oai_messages: List[Dict[str, Any]] = list(messages)
            max_steps = kwargs.pop("max_steps", 8)

            for step_idx in range(max_steps):
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=oai_messages,
                    tools=self._tools,
                )

                msg = resp.choices[0].message
                tool_calls = msg.tool_calls or []
                _dbg(f"step {step_idx}: assistant content:", (msg.content or "").strip())
                _dbg(f"step {step_idx}: tool_calls count:", len(tool_calls))

                # If the model returned tool calls, execute them and feed results back
                if tool_calls:
                    # Append assistant message with the tool_calls for proper threading
                    assistant_record = {
                        "role": "assistant",
                        "content": msg.content or "",
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments,
                                },
                            }
                            for tc in tool_calls
                        ],
                    }
                    oai_messages.append(assistant_record)

                    # Execute each tool call and append a corresponding tool message
                    for tc in tool_calls:
                        name = tc.function.name
                        try:
                            args = json.loads(tc.function.arguments or "{}")
                        except Exception:
                            args = {}

                        result_payload: Dict[str, Any]
                        try:
                            if name not in self.func_map:
                                raise ValueError(f"Unknown tool: {name}")
                            fn = self.func_map[name]
                            safe_args = _filter_kwargs(fn, args if isinstance(args, dict) else {})
                            _dbg(f"step {step_idx}: executing {name} with args:", safe_args)
                            result = fn(**safe_args)
                            _dbg(f"step {step_idx}: result from {name}:", result)
                            result_payload = {"ok": True, "result": result}
                        except Exception as e:
                            logger.error(f"Error executing tool '{name}': {e}")
                            result_payload = {"ok": False, "error": str(e)}

                        oai_messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "content": json.dumps(result_payload),
                            }
                        )

                    # Continue loop to let the model consume tool outputs
                    continue

                # No tool calls: return the assistant content as final answer
                return (msg.content or "").strip()

            # Safety: if we exit due to max_steps, return a concise message
            return "Reached tool-calling step limit without a final response."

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
