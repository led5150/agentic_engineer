python - <<'PY'
import os, asyncio
from agentic_engineer.llm.providers.ollama import OllamaProvider

def add(a: int, b: int) -> int:
    return int(a) + int(b)

def multiply(a: int, b: int) -> int:
    return int(a) * int(b)

async def main():
    model = os.getenv('TEST_OLLAMA_MODEL', 'gpt-oss:20b')
    prov = OllamaProvider(model=model, tools=[add, multiply])
    messages = [
        {"role": "system", "content": "You are a math assistant. Use tools to compute results."},
        {"role": "user", "content": "What is (5 * 2) + (5 * 2)? Answer with just the number."}
    ]
    result = await prov.chat_with_tools(
        messages=messages,
        multi_step=True,
        max_steps=8,
        debug=True,
        prefer_last_tool_result=True,
        tool_results_as_text=True,
    )
    print("FINAL:", result)

asyncio.run(main())
PY