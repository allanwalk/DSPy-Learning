"""
LabeledFewShot 效果演示
展示優化前後的顯著差異
"""

import dspy
from dspy.teleprompt import LabeledFewShot

# 配置語言模型
HOST = "http://192.168.0.156:8000"
MODEL = "openai//tmp/k8s/model/Qwen3-4B"

lm = dspy.LM(
    model=MODEL,
    api_base=HOST + "/v1",
    api_key="sk-local",
    max_tokens=1024,
    temperature=0.7,  # 降低溫度以獲得更一致的結果
)

dspy.configure(lm=lm)

# 定義一個數學問題解答程序
class MathSolver(dspy.Module):
    def __init__(self):
        # 注意：這裡不給任何指導，讓模型自己猜測格式
        self.solve = dspy.Predict('problem -> solution')
    
    def forward(self, problem):
        return self.solve(problem=problem)

# 準備訓練數據集 - 包含清晰的格式示範
trainset = [
    dspy.Example(
        problem="計算 15 + 27",
        solution="步驟1: 15 + 27\n步驟2: 42\n答案: 42"
    ).with_inputs('problem'),
    
    dspy.Example(
        problem="計算 8 × 6", 
        solution="步驟1: 8 × 6\n步驟2: 48\n答案: 48"
    ).with_inputs('problem'),
    
    dspy.Example(
        problem="計算 100 - 34",
        solution="步驟1: 100 - 34\n步驟2: 66\n答案: 66"
    ).with_inputs('problem'),
    
    dspy.Example(
        problem="計算 72 ÷ 8",
        solution="步驟1: 72 ÷ 8\n步驟2: 9\n答案: 9"
    ).with_inputs('problem'),
    
    dspy.Example(
        problem="計算 25 + 17 - 8",
        solution="步驟1: 25 + 17 = 42\n步驟2: 42 - 8 = 34\n答案: 34"
    ).with_inputs('problem'),
]

# 測試問題
test_problems = [
    "計算 23 + 45",
    "計算 7 × 9", 
    "計算 85 - 29",
    "計算 56 ÷ 7",
    "計算 12 + 8 × 3"
]

print("="*60)
print("LabeledFewShot 效果對比演示")
print("="*60)

# 測試原始程序（沒有範例指導）
print("\n[原始程序] (0-shot，沒有範例):")
print("-"*40)
original_program = MathSolver()

for i, problem in enumerate(test_problems[:3]):  # 只測試前3個
    result = original_program(problem=problem)
    print(f"{i+1}. 問題: {problem}")
    print(f"   回答: {result.solution}")
    print()

# 使用 LabeledFewShot 優化器
print("\n[LabeledFewShot 優化後] (3-shot，有範例指導):")
print("-"*50)

optimizer = LabeledFewShot(k=3)  # 使用3個範例
optimized_program = optimizer.compile(original_program, trainset=trainset)

for i, problem in enumerate(test_problems[:3]):  # 測試相同的問題
    result = optimized_program(problem=problem)
    print(f"{i+1}. 問題: {problem}")
    print(f"   回答: {result.solution}")
    print()

print("="*60)
print("觀察重點:")
print("1. 原始程序的回答格式可能不一致或不清晰")
print("2. 優化後的程序會學習訓練範例的格式")
print("3. 優化後更可能按照 '步驟1 -> 步驟2 -> 答案' 的格式回答")
print("="*60)

# 展示內部的 few-shot 範例
print("\n[範例展示] LabeledFewShot 自動添加的範例提示:")
print("-"*40)
print("優化器會在每次查詢前自動添加類似這樣的範例:")
for i, example in enumerate(trainset[:3]):
    print(f"\n範例 {i+1}:")
    print(f"問題: {example.problem}")
    print(f"解答: {example.solution}")