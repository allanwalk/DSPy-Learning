"""
簡化的 DSPy Optimizer 測試
先驗證基本功能是否正常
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
    temperature=0.2,
)

dspy.configure(lm=lm)

# 簡單的程序
class SimpleClassifier(dspy.Module):
    def __init__(self):
        self.classify = dspy.Predict('text -> sentiment')
    
    def forward(self, text):
        return self.classify(text=text)

# 準備小量訓練數據
trainset = [
    dspy.Example(text="很棒!", sentiment="positive").with_inputs('text'),
    dspy.Example(text="很糟糕", sentiment="negative").with_inputs('text'),
    dspy.Example(text="還可以", sentiment="neutral").with_inputs('text'),
]

print("=== 測試原始程序 ===")
program = SimpleClassifier()
test_result = program(text="這個很好")
print(f"原始結果: {test_result.sentiment}")

print("\n=== 使用 LabeledFewShot 優化器 ===")
try:
    # 使用最簡單的優化器
    optimizer = LabeledFewShot(k=2)  # 只使用2個範例
    optimized = optimizer.compile(program, trainset=trainset)
    
    optimized_result = optimized(text="這個很好")
    print(f"優化後結果: {optimized_result.sentiment}")
    print("優化器測試成功！")
    
except Exception as e:
    print(f"優化器測試失敗: {e}")
    import traceback
    traceback.print_exc()