"""Ollama LLM provider implementation."""
import json
import logging
from typing import Any, Callable, Dict, List, Optional, Type, TypeVar
import inspect

import ollama
from pydantic import BaseModel

from ..base import LLMProvider

logger = logging.getLogger(__name__)

T = TypeVar('T', bound=BaseModel)



class OllamaProvider(LLMProvider):
    """LLM provider for Ollama models."""
    
    def __init__(self, model: str, tools: list[Callable[..., Any]] = [], **kwargs):
        """Initialize the Ollama provider.
        
        Args:
            model: Model name (e.g., 'gpt-oss:20b')
            tools: List of tools to be used by the model
            **kwargs: Additional Ollama client options
        """
        self.model = model
        self.client = ollama
        self._tools = {}
        self.update_tools(tools)
        self.options = kwargs
        self.tools = tools
        
        # Test connection
        try:
            self.client.list()
        except Exception as e:
            logger.error(f"Failed to connect to Ollama: {e}")
            raise RuntimeError("Failed to connect to Ollama. Is it running?")
    
    async def chat_structured(
        self,
        messages: List[Dict[str, str]],
        response_schema: Type[T],
        **kwargs
    ) -> T:
        """Get a structured response from the Ollama model."""
        try:
            # Convert Pydantic model to JSON schema
            schema = response_schema.model_json_schema()
            
            # Make the API call
            response = self.client.chat(
                model=self.model,
                messages=messages,
                format=schema,
                stream=False,
                **{**self.options, **kwargs}
            )
            
            # Parse and validate the response
            try:
                content = response['message']['content']
                return response_schema.model_validate_json(content)
            except Exception as e:
                logger.error(f"Failed to parse Ollama response: {e}")
                raise ValueError(f"Invalid response format from Ollama: {e}")
                
        except Exception as e:
            logger.error(f"Ollama API error: {e}")
            raise
    
    def update_tools(self, tools: List[Callable[..., Any]]) -> None:
        """Update the tools available to this provider.
        
        Args:
            tools: List of callable tools to make available
        """
        self._tools = {tool.__name__: tool for tool in tools if callable(tool)}
        self.tools = list(self._tools.values())
        logger.debug(f"Updated tools: {list(self._tools.keys())}")
    
    async def chat_with_tools(
        self,
        messages: List[Dict[str, str]],
        tools: Optional[List[Callable[..., Any]]] = None,
        **kwargs
    ) -> Any:
        """Chat with the Ollama model, allowing it to call tools."""
        try:
            # Backward-compatible behavior toggle
            multi_step: bool = kwargs.pop("multi_step", False)
            debug: bool = kwargs.pop("debug", False)
            # New optional behaviors
            prefer_last_tool_result: bool = kwargs.pop("prefer_last_tool_result", False)
            tool_results_as_text: bool = kwargs.pop("tool_results_as_text", False)

            def _dbg(*a: Any, **k: Any) -> None:
                if debug:
                    print("DEBUG[Ollama]", *a)

            # Helper to filter kwargs to a function's signature
            def _filter_kwargs(fn: Callable[..., Any], raw: Dict[str, Any]) -> Dict[str, Any]:
                sig = inspect.signature(fn)
                return {k: v for k, v in (raw or {}).items() if k in sig.parameters}

            if not multi_step:
                # Original single-step behavior: execute the first tool call (if any) and return its Python result
                resp = self.client.chat(
                    model=self.model,
                    messages=messages,
                    tools=self.tools,
                    **{**self.options, **kwargs}
                )

                msg = resp["message"] if isinstance(resp, dict) else resp.message
                tool_calls = msg.get("tool_calls") if isinstance(msg, dict) else (getattr(msg, "tool_calls", None) or [])

                _dbg("single-step response msg content:", (msg.get("content") if isinstance(msg, dict) else (msg.content or "")).strip())
                if tool_calls:
                    _dbg(f"single-step tool_calls count: {len(tool_calls)}")
                else:
                    _dbg("single-step: no tool calls; returning assistant content")

                # Normalize dict-based tool calls to objects with .function.name/.function.arguments
                if isinstance(tool_calls, list) and tool_calls and isinstance(tool_calls[0], dict):
                    class _Obj:
                        def __init__(self, d: Dict[str, Any]):
                            fn = d.get("function", {})
                            self.function = type("_FN", (), {
                                "name": fn.get("name"),
                                "arguments": fn.get("arguments"),
                            })
                    tool_calls = [_Obj(tc) for tc in tool_calls]

                # If no tool call, return assistant content as text
                if not tool_calls:
                    content = msg.get("content", "") if isinstance(msg, dict) else (msg.content or "")
                    return (content or "").strip()

                call = tool_calls[0]
                name = call.function.name
                args = call.function.arguments
                # Parse arguments if provided as JSON string
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {}
                if not isinstance(args, dict):
                    args = {}

                _dbg("single-step executing:", name, "args:", args)

                try:
                    fn = next(f for f in self.tools if f.__name__ == name)
                except StopIteration:
                    raise ValueError(f"Unknown tool: {name}")

                # Filter unexpected kwargs (e.g., 'c')
                safe_args = _filter_kwargs(fn, args)
                result = fn(**safe_args)
                _dbg("single-step result:", result)
                return result

            # Multi-step loop: execute tool calls iteratively and provide results back to the model
            ola_messages: List[Dict[str, Any]] = list(messages)
            max_steps = kwargs.pop("max_steps", 8)
            last_tool_result: Any = None

            for step_idx in range(max_steps):
                _dbg(f"step {step_idx}: sending {len(ola_messages)} messages")
                resp = self.client.chat(
                    model=self.model,
                    messages=ola_messages,
                    tools=self.tools,
                    stream=False,
                    **{**self.options, **kwargs}
                )

                msg = resp["message"] if isinstance(resp, dict) else resp.message
                tool_calls = msg.get("tool_calls") if isinstance(msg, dict) else (getattr(msg, "tool_calls", None) or [])
                _dbg(f"step {step_idx}: assistant content:", (msg.get("content") if isinstance(msg, dict) else (msg.content or "")).strip())
                _dbg(f"step {step_idx}: tool_calls count:", len(tool_calls) if isinstance(tool_calls, list) else 0)

                # Convert to a normalized list of tool call objects with .id/.function.name/.function.arguments
                if isinstance(tool_calls, list) and tool_calls and isinstance(tool_calls[0], dict):
                    # Normalize dict-based tool calls
                    class _Obj:
                        def __init__(self, d: Dict[str, Any]):
                            self.id = d.get("id")
                            self.type = d.get("type")
                            fn = d.get("function", {})
                            self.function = type("_FN", (), {
                                "name": fn.get("name"),
                                "arguments": fn.get("arguments"),
                            })
                    tool_calls = [_Obj(tc) for tc in tool_calls]

                if tool_calls:
                    # Enforce sequential execution: process only the FIRST tool call per step
                    first_tc = tool_calls[0]
                    tc_id = getattr(first_tc, "id", None) or f"ollama_call_{step_idx}_0"
                    _dbg(
                        "step",
                        step_idx,
                        ": enforcing sequential tool calls; will execute only the first tool call this turn:",
                        first_tc.function.name,
                    )

                    # Append assistant message including only the first tool_call for context
                    assistant_record = {
                        "role": "assistant",
                        "content": msg.get("content", "") if isinstance(msg, dict) else (msg.content or ""),
                        "tool_calls": [
                            {
                                "id": tc_id,
                                "type": "function",
                                "function": {
                                    "name": first_tc.function.name,
                                    "arguments": first_tc.function.arguments,
                                },
                            }
                        ],
                    }
                    ola_messages.append(assistant_record)

                    # Execute the first tool call and append its result
                    name = first_tc.function.name
                    raw_args = first_tc.function.arguments
                    _dbg(f"step {step_idx}: will call tool {name} with raw args:", raw_args)
                    if isinstance(raw_args, str):
                        try:
                            raw_args = json.loads(raw_args)
                        except Exception:
                            raw_args = {}
                    if not isinstance(raw_args, dict):
                        raw_args = {}

                    try:
                        fn = next(f for f in self.tools if f.__name__ == name)
                    except StopIteration:
                        fn = None

                    if fn is None:
                        result_payload = {"ok": False, "error": f"Unknown tool: {name}"}
                        tool_content = (
                            f"ERROR: {result_payload['error']}" if tool_results_as_text else json.dumps(result_payload)
                        )
                    else:
                        try:
                            safe_args = _filter_kwargs(fn, raw_args)
                            _dbg(f"step {step_idx}: executing {name} with args:", safe_args)
                            result = fn(**safe_args)
                            _dbg(f"step {step_idx}: result from {name}:", result)
                            result_payload = {"ok": True, "result": result}
                            last_tool_result = result
                            tool_content = str(result) if tool_results_as_text else json.dumps(result_payload)
                        except Exception as e:
                            logger.error(f"Error executing tool '{name}': {e}")
                            result_payload = {"ok": False, "error": str(e)}
                            tool_content = (
                                f"ERROR: {result_payload['error']}" if tool_results_as_text else json.dumps(result_payload)
                            )

                    ola_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "content": tool_content,
                        }
                    )

                    # Continue to next step so the model can consume the tool output before deciding another call
                    continue

                # No tool calls: return final assistant content
                final_content = msg.get("content") if isinstance(msg, dict) else (msg.content or "")
                if prefer_last_tool_result and last_tool_result is not None:
                    _dbg("final: returning last tool result due to prefer_last_tool_result=True")
                    return str(last_tool_result)
                _dbg("final assistant content (no tools):", (final_content or "").strip())
                return (final_content or "").strip()

            return "Reached tool-calling step limit without a final response."

        except Exception as e:
            logger.error(f"Ollama tool call error: {e}")
            raise
    
    async def generate_embeddings(
        self,
        texts: List[str],
        **kwargs
    ) -> List[List[float]]:
        """Generate embeddings using Ollama."""
        try:
            results = []
            for text in texts:
                response = self.client.embeddings(
                    model=self.model,
                    prompt=text,
                    **{**self.options, **kwargs}
                )
                results.append(response['embedding'])
            return results
        except Exception as e:
            logger.error(f"Ollama embeddings error: {e}")
            raise
