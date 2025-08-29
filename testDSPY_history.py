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

# 快速測試
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

class QA(dspy.Signature):
    question: str = dspy.InputField()
    history: dspy.History = dspy.InputField()
    answer: str = dspy.OutputField()

predict = dspy.Predict(QA)
history = dspy.History(messages=[])

while True:
    question = input("Type your question, end conversation by typing 'finish': ")
    if question == "finish":
        break
    outputs = predict(question=question, history=history)
    print(f"\n{outputs.answer}\n")
    history.messages.append({"question": question, **outputs})

dspy.inspect_history()