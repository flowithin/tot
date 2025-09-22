import os
import time

import backoff
import openai
from vllm import LLM, SamplingParams

completion_tokens = prompt_tokens = 0

llm = LLM(model="/scratch/bcjw/jwu26/Qwen3-8B/")

api_key = os.getenv("OPENAI_API_KEY", "")
if api_key != "":
    openai.api_key = api_key
else:
    print("Warning: OPENAI_API_KEY is not set")
    
api_base = os.getenv("OPENAI_API_BASE", "")
if api_base != "":
    print("Warning: OPENAI_API_BASE is set to {}".format(api_base))
    openai.api_base = api_base

def completions_with_backoff(**kwargs):
    # Extract parameters from kwargs
    temperature = kwargs.get('temperature', 0.7)  # default temperature
    messages = kwargs.get('messages', [])
    
    sampParam = SamplingParams(temperature=temperature, top_p=0.95)
    prompt = "\n".join([f"{m['role']}: {m['content']}" for m in messages])
    print(prompt)
    return llm.generate(prompt, sampParam)


def gpt(prompt, model="gpt-4", temperature=0.7, max_tokens=1000, n=1, stop=None) -> list:
    messages = [{"role": "user", "content": prompt}]
    return chatgpt(messages, model=model, temperature=temperature, max_tokens=max_tokens, n=n, stop=stop)
    
def chatgpt(messages, model="gpt-4", temperature=0.7, max_tokens=1000, n=1, stop=None) -> list:
    global completion_tokens, prompt_tokens
    outputs = []
    start = time.perf_counter()
    while n > 0:
        cnt = min(n, 20)
        n -= cnt
        res = completions_with_backoff(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens, n=cnt, stop=stop)
        outputs.extend([output.outputs[0].text for output in res])
        # log completion tokens
        #completion_tokens += res.usage.completion_tokens
        #prompt_tokens += res.usage.prompt_tokens
    end = time.perf_counter()
    
    #print(f"Message: {messages}, this genertation consumes {end - start}s")
    return outputs
    
def gpt_usage(backend="gpt-4"):
    global completion_tokens, prompt_tokens
    if backend == "gpt-4":
        cost = completion_tokens / 1000 * 0.06 + prompt_tokens / 1000 * 0.03
    elif backend == "gpt-3.5-turbo":
        cost = completion_tokens / 1000 * 0.002 + prompt_tokens / 1000 * 0.0015
    elif backend == "gpt-4o":
        cost = completion_tokens / 1000 * 0.00250 + prompt_tokens / 1000 * 0.01
    return {"completion_tokens": completion_tokens, "prompt_tokens": prompt_tokens, "cost": cost}
