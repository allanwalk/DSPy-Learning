import dspy

HOST = "http://192.168.0.156:8000"   # 換成你的位址
MODEL = "openai//tmp/k8s/model/Qwen3-4B"        # 注意 openai/ 前綴 + 你的 model_id

lm = dspy.LM(
    model=MODEL,
    api_base=HOST + "/v1",
    api_key="sk-local",           # vLLM 預設不驗證，給個字串即可
    max_tokens=1024,
    temperature=0.2,
    timeout=120
)

dspy.configure(lm=lm)



class BasicQA(dspy.Signature):
    """Answer questions with short factoid answers."""

    question: str = dspy.InputField()
    answer: str = dspy.OutputField(desc="often between 1 and 5 words")


### dspy.ChainOfThought


generate_answer = dspy.ChainOfThought(BasicQA)

# Call the predictor on a particular input alongside a hint.
question='What is the color of the sky?'
pred = generate_answer(question=question)

print(f"Question: {question}")
print(f"Final Predicted Answer (after ProgramOfThought process): {pred.answer}")


### dspy.ProgramOfThought


pot = dspy.ProgramOfThought(BasicQA)

question = 'Sarah has 5 apples. She buys 7 more apples from the store. How many apples does Sarah have now?'
result = pot(question=question)

print(f"Question: {question}")
print(f"Final Predicted Answer (after ProgramOfThought process): {result.answer}")


### dspy.ReAct


react_module = dspy.ReAct(BasicQA)

question = 'Sarah has 5 apples. She buys 7 more apples from the store. How many apples does Sarah have now?'
result = react_module(question=question)

print(f"Question: {question}")
print(f"Final Predicted Answer (after ReAct process): {result.answer}")
