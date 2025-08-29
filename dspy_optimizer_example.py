"""
DSPy Optimizer 完整範例
演示如何使用不同的優化器來改善 DSPy 程序性能
"""

import dspy
from dspy.teleprompt import BootstrapFewShot, BootstrapFewShotWithRandomSearch, LabeledFewShot

# 1. 配置語言模型 (使用你的 vLLM 設定)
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

# 2. 定義自訂的 DSPy 程序
class SentimentAnalysis(dspy.Module):
    """情感分析模組"""
    def __init__(self):
        self.classify = dspy.ChainOfThought('text -> sentiment, confidence: float')
    
    def forward(self, text):
        return self.classify(text=text)

# 3. 準備訓練數據集
trainset = [
    dspy.Example(text="這個產品真的很棒!", sentiment="positive", confidence=0.9).with_inputs('text'),
    dspy.Example(text="服務態度很差", sentiment="negative", confidence=0.8).with_inputs('text'),
    dspy.Example(text="還可以，普通", sentiment="neutral", confidence=0.6).with_inputs('text'),
    dspy.Example(text="我非常滿意這次購物體驗", sentiment="positive", confidence=0.9).with_inputs('text'),
    dspy.Example(text="完全不推薦", sentiment="negative", confidence=0.9).with_inputs('text'),
    dspy.Example(text="價格合理，品質不錯", sentiment="positive", confidence=0.7).with_inputs('text'),
    dspy.Example(text="交貨太慢了", sentiment="negative", confidence=0.7).with_inputs('text'),
    dspy.Example(text="沒什麼特別的", sentiment="neutral", confidence=0.6).with_inputs('text'),
]

# 4. 定義評估指標
def sentiment_metric(gold, pred, trace=None):
    """自定義評估指標：情感分類準確率"""
    return gold.sentiment.lower() == pred.sentiment.lower()

# 5. 創建原始程序並測試
print("=== 原始程序測試 ===")
program = SentimentAnalysis()
test_input = "這個電影太無聊了"
result = program(text=test_input)
print(f"輸入: {test_input}")
print(f"情感: {result.sentiment}")
print(f"信心度: {result.confidence}")
print()

# 6. 使用 LabeledFewShot 優化器
print("=== 使用 LabeledFewShot 優化器 ===")
labeled_optimizer = LabeledFewShot(k=3)  # 使用3個範例
optimized_labeled = labeled_optimizer.compile(program, trainset=trainset)

result_labeled = optimized_labeled(text=test_input)
print(f"優化後情感: {result_labeled.sentiment}")
print(f"優化後信心度: {result_labeled.confidence}")
print()

# 7. 使用 BootstrapFewShot 優化器
print("=== 使用 BootstrapFewShot 優化器 ===")
bootstrap_optimizer = BootstrapFewShot(
    metric=sentiment_metric,
    max_labeled_demos=2,      # 使用2個標記的範例
    max_bootstrapped_demos=2   # 生成2個自舉範例
)

optimized_bootstrap = bootstrap_optimizer.compile(program, trainset=trainset)
result_bootstrap = optimized_bootstrap(text=test_input)
print(f"Bootstrap優化後情感: {result_bootstrap.sentiment}")
print(f"Bootstrap優化後信心度: {result_bootstrap.confidence}")
print()

# 8. 使用 BootstrapFewShotWithRandomSearch 優化器（更強大）
print("=== 使用 BootstrapFewShotWithRandomSearch 優化器 ===")
random_search_optimizer = BootstrapFewShotWithRandomSearch(
    metric=sentiment_metric,
    max_labeled_demos=2,
    max_bootstrapped_demos=3,
    num_candidate_programs=5  # 嘗試5個候選程序
)

try:
    optimized_rs = random_search_optimizer.compile(program, trainset=trainset)
    result_rs = optimized_rs(text=test_input)
    print(f"隨機搜索優化後情感: {result_rs.sentiment}")
    print(f"隨機搜索優化後信心度: {result_rs.confidence}")
except Exception as e:
    print(f"隨機搜索優化失敗: {e}")
    print("可能需要更多訓練數據或調整參數")

print()

# 9. 批量測試不同句子
test_sentences = [
    "這家餐廳的食物令人驚艷",
    "客服回應太慢",
    "價格適中",
    "絕對不會再買",
    "還好吧"
]

print("=== 批量測試對比 ===")
print(f"{'句子':<20} {'原始':<10} {'標記優化':<10} {'自舉優化':<10}")
print("-" * 60)

for sentence in test_sentences:
    original = program(text=sentence)
    labeled = optimized_labeled(text=sentence)
    bootstrap = optimized_bootstrap(text=sentence)
    
    print(f"{sentence:<20} {original.sentiment:<10} {labeled.sentiment:<10} {bootstrap.sentiment:<10}")

# 10. 保存優化後的程序
print("\n=== 保存優化程序 ===")
optimized_bootstrap.save("optimized_sentiment_model.json")
print("已保存優化程序到 optimized_sentiment_model.json")

# 11. 載入已保存的程序示例
print("\n=== 載入程序示例 ===")
loaded_program = SentimentAnalysis()
try:
    loaded_program.load("optimized_sentiment_model.json")
    loaded_result = loaded_program(text="測試載入的模型")
    print(f"載入程序結果: {loaded_result.sentiment}")
except Exception as e:
    print(f"載入失敗: {e}")

# 12. 進階：自定義評估函數
def advanced_metric(gold, pred, trace=None):
    """進階評估：同時考慮情感分類和信心度"""
    sentiment_correct = gold.sentiment.lower() == pred.sentiment.lower()
    confidence_reasonable = 0.3 <= pred.confidence <= 1.0
    return sentiment_correct and confidence_reasonable

print("\n=== 使用進階評估指標 ===")
advanced_optimizer = BootstrapFewShot(
    metric=advanced_metric,
    max_labeled_demos=2,
    max_bootstrapped_demos=2
)

try:
    advanced_optimized = advanced_optimizer.compile(program, trainset=trainset)
    advanced_result = advanced_optimized(text="這個產品品質很棒")
    print(f"進階優化結果 - 情感: {advanced_result.sentiment}, 信心: {advanced_result.confidence}")
except Exception as e:
    print(f"進階優化失敗: {e}")