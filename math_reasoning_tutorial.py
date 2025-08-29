"""
基於 DSPy 數學教程的完整範例
演示數學推理問題的求解和優化
"""

import dspy
from dspy.teleprompt import BootstrapFewShot

# 配置本地語言模型
HOST = "http://192.168.0.156:8000"
MODEL = "openai//tmp/k8s/model/Qwen3-4B"

lm = dspy.LM(
    model=MODEL,
    api_base=HOST + "/v1",
    api_key="sk-local",
    max_tokens=1024,
    temperature=0.2,
)

dspy.configure(lm=lm)

print("DSPy 數學推理教程範例")
print("=" * 50)

# 1. 定義數學推理模組
class MathReasoner(dspy.Module):
    def __init__(self):
        # 使用 ChainOfThought 進行數學推理
        self.solve = dspy.ChainOfThought("question -> reasoning, answer")
    
    def forward(self, question):
        return self.solve(question=question)

# 2. 準備訓練數據集（數學問題和解答）
math_trainset = [
    dspy.Example(
        question="如果一個數的兩倍加上5等於17，這個數是多少？",
        reasoning="設這個數為 x。根據題意：2x + 5 = 17，所以 2x = 17 - 5 = 12，因此 x = 12 ÷ 2 = 6。",
        answer="6"
    ).with_inputs('question'),
    
    dspy.Example(
        question="一個矩形的長是8米，寬是5米，求面積。",
        reasoning="矩形面積公式為：面積 = 長 × 寬。代入數值：面積 = 8 × 5 = 40。",
        answer="40平方米"
    ).with_inputs('question'),
    
    dspy.Example(
        question="求解方程 3x - 7 = 14",
        reasoning="移項得到：3x = 14 + 7 = 21，兩邊同時除以3：x = 21 ÷ 3 = 7。",
        answer="7"
    ).with_inputs('question'),
    
    dspy.Example(
        question="一個圓的半徑是4，求其周長。",
        reasoning="圓的周長公式為：C = 2πr。代入 r = 4：C = 2π × 4 = 8π ≈ 25.13。",
        answer="8π 或約 25.13"
    ).with_inputs('question'),
    
    dspy.Example(
        question="如果 |2x - 6| = 8，求 x 的值。",
        reasoning="絕對值方程有兩種情況：(1) 2x - 6 = 8，得 2x = 14，x = 7；(2) 2x - 6 = -8，得 2x = -2，x = -1。",
        answer="x = 7 或 x = -1"
    ).with_inputs('question'),
]

# 3. 測試數學問題
test_questions = [
    "求解方程 4x + 3 = 19",
    "一個三角形的底是10cm，高是6cm，求面積",
    "如果一個數的三倍減去8等於10，這個數是什麼？",
    "計算 |5 - 2x| = 7 的解",
    "一個正方形的邊長是7，求其周長和面積"
]

# 4. 定義評估函數
def math_metric(gold, pred, trace=None):
    """簡單的數學答案匹配評估"""
    # 這裡可以實現更複雜的數學答案比較邏輯
    return str(gold.answer).lower() in str(pred.answer).lower()

print("\n=== 原始模組測試 ===")
original_module = MathReasoner()

for i, question in enumerate(test_questions[:3]):
    print(f"\n問題 {i+1}: {question}")
    try:
        result = original_module(question=question)
        print(f"推理過程: {result.reasoning}")
        print(f"答案: {result.answer}")
    except Exception as e:
        print(f"錯誤: {e}")

# 5. 使用 BootstrapFewShot 優化器
print("\n\n=== 使用 BootstrapFewShot 優化 ===")
try:
    optimizer = BootstrapFewShot(
        metric=math_metric,
        max_bootstrapped_demos=2,  # 生成2個自舉範例
        max_labeled_demos=3        # 使用3個標記範例
    )
    
    print("正在編譯優化模組...")
    optimized_module = optimizer.compile(original_module, trainset=math_trainset)
    print("優化完成！")
    
    print("\n=== 優化後模組測試 ===")
    for i, question in enumerate(test_questions[:3]):
        print(f"\n問題 {i+1}: {question}")
        try:
            result = optimized_module(question=question)
            print(f"推理過程: {result.reasoning}")
            print(f"答案: {result.answer}")
        except Exception as e:
            print(f"錯誤: {e}")
    
    # 6. 模擬評估
    print("\n=== 對比評估 ===")
    print("模擬在測試集上的性能對比：")
    
    correct_original = 0
    correct_optimized = 0
    
    for question in test_questions:
        # 原始模組
        try:
            orig_result = original_module(question=question)
            # 簡化的正確性檢查（實際中會更複雜）
            if any(keyword in orig_result.answer.lower() for keyword in ['=', '答案', '解']):
                correct_original += 1
        except:
            pass
        
        # 優化模組
        try:
            opt_result = optimized_module(question=question)
            if any(keyword in opt_result.answer.lower() for keyword in ['=', '答案', '解']):
                correct_optimized += 1
        except:
            pass
    
    print(f"原始模組準確率: {correct_original}/{len(test_questions)} = {correct_original/len(test_questions)*100:.1f}%")
    print(f"優化模組準確率: {correct_optimized}/{len(test_questions)} = {correct_optimized/len(test_questions)*100:.1f}%")

    # 7. 保存優化模組
    print("\n=== 保存模組 ===")
    optimized_module.save("math_reasoner_optimized.json")
    print("已保存優化模組到 math_reasoner_optimized.json")

except Exception as e:
    print(f"優化過程出現錯誤: {e}")
    import traceback
    traceback.print_exc()

# 8. 進階範例：程式化思考
print("\n\n=== 程式化思考範例 ===")
class MathProgramOfThought(dspy.Module):
    def __init__(self):
        # 使用 ProgramOfThought 處理需要計算的問題
        self.solve = dspy.ProgramOfThought("question -> reasoning, answer")
    
    def forward(self, question):
        return self.solve(question=question)

# 測試程式化思考
pot_module = MathProgramOfThought()
calculation_question = "計算 (25 + 17) × 3 - 48 ÷ 6"
print(f"\n計算問題: {calculation_question}")

try:
    result = pot_module(question=calculation_question)
    print(f"推理過程: {result.reasoning}")
    print(f"計算結果: {result.answer}")
except Exception as e:
    print(f"程式化思考出現錯誤: {e}")

print("\n" + "=" * 50)
print("教程完成！主要學習點：")
print("1. 使用 ChainOfThought 進行數學推理")
print("2. 通過 BootstrapFewShot 優化提升性能")
print("3. 使用 ProgramOfThought 處理計算問題")
print("4. 保存和載入優化後的模組")
print("=" * 50)