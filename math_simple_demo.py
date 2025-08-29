"""
DSPy 數學推理核心範例
基於官方教程的精簡版本
"""

import dspy

# 配置語言模型
HOST = "http://192.168.0.156:8000"
MODEL = "openai//tmp/k8s/model/Qwen3-4B"

lm = dspy.LM(
    model=MODEL,
    api_base=HOST + "/v1", 
    api_key="sk-local",
    max_tokens=512,
    temperature=0.2,
)

dspy.configure(lm=lm)

# 1. 定義簡單的數學模組
module = dspy.ChainOfThought("question -> answer")

# 2. 測試問題
question = "如果 |4x + 2| = 10 且 x < 0，求 x 的值"

print("DSPy 數學推理範例")
print("=" * 40)
print(f"問題: {question}")
print()

# 3. 獲取答案
result = module(question=question)
print("推理過程:")
print(result.reasoning)
print()
print(f"答案: {result.answer}")

# 4. 更多測試
test_cases = [
    "求解方程 3x - 7 = 14",
    "一個矩形長8米寬5米，求面積",
    "計算 (15 + 25) ÷ 8"
]

print("\n" + "=" * 40)
print("更多測試案例:")
print("=" * 40)

for i, q in enumerate(test_cases, 1):
    print(f"\n{i}. 問題: {q}")
    try:
        res = module(question=q)
        print(f"   答案: {res.answer}")
    except Exception as e:
        print(f"   錯誤: {e}")

print("\n完成！這展示了 DSPy ChainOfThought 模組的數學推理能力。")