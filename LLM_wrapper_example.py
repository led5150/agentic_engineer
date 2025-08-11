import json
from typing import Callable, Any, Optional, Type, TypeVar

# OpenAI imports
import openai
from pydantic import BaseModel
from openai import OpenAI

# Ollama imports
import ollama

T = TypeVar("T", bound=BaseModel)

class Provider:
    OPENAI = "openai"
    OLLAMA = "ollama"

from pydantic import create_model
import inspect

def create_schema_for_fn(fn: Callable) -> Type[BaseModel]:
    sig = inspect.signature(fn)
    fields = {
        name: (param.annotation, ...)
        for name, param in sig.parameters.items()
    }
    return create_model(fn.__name__, **fields)


class LLMWrapper:
    def __init__(self, provider: str, model: str):
        self.provider = provider
        self.model = model
        if provider == Provider.OPENAI:
            self.client = OpenAI()
        elif provider == Provider.OLLAMA:
            self.client = ollama
        else:
            raise ValueError("Unknown provider")

    def chat_structured(self, messages: list[dict], response_schema: Type[T]) -> T:
        if self.provider == Provider.OPENAI:
            resp = self.client.beta.chat.completions.parse(
                model=self.model,
                messages=messages,
                response_format=response_schema,
            )
            return resp.choices[0].message.parsed

        else:  # Ollama
            schema = response_schema.model_json_schema()
            resp = self.client.chat(
                model=self.model,
                messages=messages,
                format=schema,
            )
            return response_schema.model_validate_json(resp.message.content)

    def chat_with_tools(
        self,
        messages: list[dict],
        tools: list[Callable[..., Any]],
    ) -> Any:
        # NOTE: This method does not support response schemas

        if self.provider == Provider.OPENAI:
            # Convert each tool to a Pydantic model
            models = []
            func_map = {}
            for func in tools:
                # Wrap the function signature in a BaseModel
                model = create_schema_for_fn(func)
                models.append(openai.pydantic_function_tool(model))
                func_map[model.__name__] = func

            resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=models,
            )
            call = resp.choices[0].message.tool_calls[0]
            args = json.loads(call.function.arguments)
            result = func_map[call.function.name](**args)
            return result

        else:  # Ollama
            resp = ollama.chat(
                model=self.model,
                messages=messages,
                tools=tools,  # Ollama can take raw Python functions
            )

            tool_call = resp.message.tool_calls[0]
            fn = next(f for f in tools if f.__name__ == tool_call.function.name)
            args = tool_call.function.arguments
            result = fn(**args)


            return result


if __name__ == "__main__":
    """
    Example usage of the LLMWrapper class.
    
    Defines a unified LLMWrapper to switch providers.

    Structured outputs:

    OpenAI: uses .parse() + .parsed.

    Ollama: uses format= + Pydantic validation.

    Tool calling:

    Traps tool calls, executes Python function, and optionally continues conversation for annotated responses.
    
    """
    
    # Example Structured Output
    class Sentiment(BaseModel):
        sentiment: str
        confidence: float

    # For OpenAI
    wrapper = LLMWrapper(Provider.OPENAI, "gpt-4o-mini")
    
    # For Ollama
    # wrapper = LLMWrapper(Provider.OLLAMA, "llama3.2:latest")
    resp = wrapper.chat_structured(
        messages=[{"role": "user", "content": "Sentiment of 'I think my wife is beautiful!!'?"}],
        response_schema=Sentiment
    )
    print(resp.sentiment)
    print(resp.confidence)

    def add(a: int, b: int) -> int:
        return int(a) + int(b)

    def sub(a: int, b: int) -> int:
        return int(a) - int(b)

    def mul(a: int, b: int) -> int:
        return int(a) * int(b)

    def div(a: float, b: float) -> float:
        return float(a) / float(b)  

    # For OpenAI
    # wrapper = LLMWrapper(Provider.OPENAI, "gpt-4o-mini")
    
    # For Ollama
    # wrapper = LLMWrapper(Provider.OLLAMA, "llama3.2:latest")
    res = wrapper.chat_with_tools(
        messages=[{"role": "user", "content": "What is 3 + 2?"}],
        tools=[add, sub, mul, div]
    )
    # test the other tools
    print(res)
    
    res = wrapper.chat_with_tools(
        messages=[{"role": "user", "content": "What is 3 - 2?"}],
        tools=[add, sub, mul, div]
    )
    print(res)
    
    res = wrapper.chat_with_tools(
        messages=[{"role": "user", "content": "What is 3 * 2?"}],
        tools=[add, sub, mul, div]
    )
    print(res)
    
    res = wrapper.chat_with_tools(
        messages=[{"role": "user", "content": "What is 3 / 2?"}],
        tools=[add, sub, mul, div]
    )
    print(res)
