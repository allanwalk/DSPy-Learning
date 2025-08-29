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

# 定義輸入輸出結構
class MathProblem(dspy.Signature):
    question = dspy.InputField()
    answer = dspy.OutputField()

# 建立一個 ChainOfThought 模組
cot = dspy.ChainOfThought(MathProblem)

# 再接上 PythonInterpreter，讓 LLM 可以算數
python_exec = dspy.PythonInterpreter()

# Pipeline: 問數學 → 先 CoT 推理 → 再用 Python 計算
def pipeline(question):
    reasoning = cot(question=question)
    print("模型推理過程：", reasoning.answer)

    result = python_exec(code=reasoning.answer)
    return result.output

# 測試
print(pipeline("What is 123 * 456?"))
