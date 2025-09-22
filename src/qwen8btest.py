from vllm import LLM, SamplingParams

llm = LLM(model="/scratch/bcjw/jwu26/Qwen3-8B/")

prompt = "Hello, world!"
sampParam = SamplingParams(temperature=0.7, top_p=0.95)
res = llm.generate(prompt, sampParam)
print(res.outputs[0].text)