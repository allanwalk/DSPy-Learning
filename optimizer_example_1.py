"""
DSPy Optimizer 範例 1：情感分析系統優化
展示從基礎到高級的多種優化器使用，包含完整的評估和比較流程
"""

import dspy
import random
from typing import Literal
from datetime import datetime

# 配置語言模型
dspy.configure(lm=dspy.LM('openai/gpt-4o-mini'))

print("=== DSPy Optimizer 範例 1：情感分析系統優化 ===\n")

# 1. 準備訓練和測試數據
print("1. 準備數據集")
print("-" * 50)

# 模擬真實的情感分析數據集
raw_data = [
    ("這部電影真的很棒，演員表演很到位", "正面"),
    ("服務態度太差了，等了很久都沒人理", "負面"),
    ("產品質量還不錯，價格也合理", "正面"),
    ("網站經常出問題，體驗很糟糕", "負面"),
    ("今天天氣很好，心情也很愉快", "正面"),
    ("交通堵塞讓我很煩躁", "負面"),
    ("這本書內容豐富，很有啟發性", "正面"),
    ("客服回復太慢，問題沒有解決", "負面"),
    ("餐廳環境優雅，食物也很美味", "正面"),
    ("產品包裝破損，很失望", "負面"),
    ("同事們都很友善，工作氛圍不錯", "正面"),
    ("系統操作複雜，不太好用", "負面"),
    ("演唱會現場氣氛熱烈，很享受", "正面"),
    ("快遞延遲配送，影響了計劃", "負面"),
    ("這個應用界面設計很清爽", "正面"),
    ("價格偏高，性價比不太好", "負面"),
    ("老師講解得很清楚，學到了很多", "正面"),
    ("網路連接不穩定，影響使用", "負面"),
    ("朋友推薦的餐廳確實不錯", "正面"),
    ("售後服務跟不上，有待改善", "負面"),
]

# 轉換為DSPy Example格式
dataset = [dspy.Example(text=text, label=label) for text, label in raw_data]
random.shuffle(dataset)

# 分割數據集
train_size = int(len(dataset) * 0.6)
dev_size = int(len(dataset) * 0.2)

trainset = dataset[:train_size]
devset = dataset[train_size:train_size + dev_size]
testset = dataset[train_size + dev_size:]

print(f"訓練集大小: {len(trainset)}")
print(f"驗證集大小: {len(devset)}")
print(f"測試集大小: {len(testset)}")
print()

# 2. 定義基礎程序和評估指標
print("2. 定義基礎程序和評估指標")
print("-" * 50)

class SentimentClassification(dspy.Signature):
    """情感分析：判斷文本的情感傾向"""
    text: str = dspy.InputField(desc="待分析的文本內容")
    sentiment: Literal["正面", "負面"] = dspy.OutputField(desc="情感分類結果")

# 基礎分類器
base_classifier = dspy.ChainOfThought(SentimentClassification)

# 定義評估指標
def accuracy_metric(example, pred, trace=None):
    """準確率評估指標"""
    return float(example.label == pred.sentiment)

def comprehensive_metric(example, pred, trace=None):
    """綜合評估指標：結合準確性和推理質量"""
    # 基礎準確性
    accuracy = float(example.label == pred.sentiment)
    
    # 推理質量評分（簡化版）
    reasoning_quality = 0.0
    if hasattr(pred, 'reasoning') and pred.reasoning:
        # 檢查推理是否包含關鍵情感詞
        positive_words = ['好', '棒', '優', '美', '愉快', '滿意', '喜歡']
        negative_words = ['差', '糟', '壞', '慢', '問題', '失望', '煩躁']
        
        reasoning_text = pred.reasoning.lower()
        pos_count = sum(1 for word in positive_words if word in reasoning_text)
        neg_count = sum(1 for word in negative_words if word in reasoning_text)
        
        if (pos_count > neg_count and pred.sentiment == "正面") or \
           (neg_count > pos_count and pred.sentiment == "負面"):
            reasoning_quality = 0.3
    
    return accuracy + reasoning_quality

# 測試基礎分類器
print("測試基礎分類器:")
sample_text = "這個產品質量很不錯，我很滿意"
base_result = base_classifier(text=sample_text)
print(f"輸入: {sample_text}")
print(f"分類: {base_result.sentiment}")
print(f"推理: {base_result.reasoning}")
print()

# 3. 優化器1：LabeledFewShot - 基礎示例選擇
print("3. 優化器1：LabeledFewShot - 基礎示例選擇")
print("-" * 50)

from dspy.teleprompt import LabeledFewShot

labeled_optimizer = LabeledFewShot(k=4)  # 選擇4個示例
labeled_classifier = labeled_optimizer.compile(base_classifier, trainset=trainset)

print("LabeledFewShot 優化完成")
print("測試優化後效果:")
test_result = labeled_classifier(text=sample_text)
print(f"分類: {test_result.sentiment}")
print(f"推理: {test_result.reasoning}")
print()

# 4. 優化器2：BootstrapFewShot - 自舉示例生成
print("4. 優化器2：BootstrapFewShot - 自舉示例生成")
print("-" * 50)

from dspy.teleprompt import BootstrapFewShot

bootstrap_optimizer = BootstrapFewShot(
    metric=accuracy_metric,
    max_bootstrapped_demos=3,  # 生成3個自舉示例
    max_labeled_demos=2        # 加上2個標記示例
)

print("開始BootstrapFewShot優化...")
bootstrap_classifier = bootstrap_optimizer.compile(base_classifier, trainset=trainset)

print("BootstrapFewShot 優化完成")
print("測試優化後效果:")
test_result = bootstrap_classifier(text=sample_text)
print(f"分類: {test_result.sentiment}")
print(f"推理: {test_result.reasoning}")
print()

# 5. 優化器3：MIPROv2 - 高級指令和示例優化
print("5. 優化器3：MIPROv2 - 高級指令和示例優化")
print("-" * 50)

from dspy.teleprompt import MIPROv2

mipro_optimizer = MIPROv2(
    metric=comprehensive_metric,
    auto="light",  # 使用輕量級配置加快速度
    num_threads=2,
    max_bootstrapped_demos=2,
    max_labeled_demos=2
)

print("開始MIPROv2優化（這可能需要一些時間）...")
mipro_classifier = mipro_optimizer.compile(base_classifier, trainset=trainset)

print("MIPROv2 優化完成")
print("測試優化後效果:")
test_result = mipro_classifier(text=sample_text)
print(f"分類: {test_result.sentiment}")
print(f"推理: {test_result.reasoning}")
print()

# 6. 優化器4：集成優化
print("6. 優化器4：集成優化")
print("-" * 50)

from dspy.teleprompt import Ensemble

# 創建多個不同的分類器變體
classifiers = [labeled_classifier, bootstrap_classifier, mipro_classifier]

# 創建集成
ensemble_optimizer = Ensemble(reduce_fn=dspy.majority)
ensemble_classifier = ensemble_optimizer.compile(classifiers)

print("集成優化完成")
print("測試集成分類器:")
test_result = ensemble_classifier(text=sample_text)
print(f"分類: {test_result.sentiment}")
print()

# 7. 性能評估和比較
print("7. 性能評估和比較")
print("-" * 50)

def evaluate_classifier(classifier, dataset, name):
    """評估分類器性能"""
    correct = 0
    total = len(dataset)
    
    for example in dataset:
        try:
            prediction = classifier(text=example.text)
            if prediction.sentiment == example.label:
                correct += 1
        except Exception as e:
            print(f"評估錯誤: {e}")
            continue
    
    accuracy = correct / total if total > 0 else 0
    return accuracy

# 評估所有分類器
classifiers_to_test = {
    "基礎分類器": base_classifier,
    "LabeledFewShot": labeled_classifier,
    "BootstrapFewShot": bootstrap_classifier,
    "MIPROv2": mipro_classifier,
    "集成分類器": ensemble_classifier
}

print("在驗證集上的性能比較:")
print("=" * 60)
results = {}

for name, classifier in classifiers_to_test.items():
    print(f"評估 {name}...")
    accuracy = evaluate_classifier(classifier, devset, name)
    results[name] = accuracy
    print(f"{name:15}: {accuracy:.3f} ({accuracy*100:.1f}%)")

# 找出最佳分類器
best_classifier_name = max(results, key=results.get)
best_accuracy = results[best_classifier_name]

print(f"\n最佳分類器: {best_classifier_name} (準確率: {best_accuracy:.3f})")
print()

# 8. 錯誤案例分析
print("8. 錯誤案例分析")
print("-" * 50)

best_classifier = classifiers_to_test[best_classifier_name]
error_cases = []

for example in devset:
    try:
        prediction = best_classifier(text=example.text)
        if prediction.sentiment != example.label:
            error_cases.append({
                'text': example.text,
                'true_label': example.label,
                'pred_label': prediction.sentiment,
                'reasoning': getattr(prediction, 'reasoning', 'N/A')
            })
    except:
        continue

print(f"錯誤案例數量: {len(error_cases)}")
if error_cases:
    print("前3個錯誤案例:")
    for i, case in enumerate(error_cases[:3], 1):
        print(f"\n錯誤案例 {i}:")
        print(f"  文本: {case['text']}")
        print(f"  真實標籤: {case['true_label']}")
        print(f"  預測標籤: {case['pred_label']}")
        print(f"  推理過程: {case['reasoning'][:100]}...")

# 9. 保存最佳模型
print(f"\n9. 保存最佳模型")
print("-" * 50)

model_path = f"D:\工作\DSPy-Learning\best_sentiment_classifier_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
best_classifier.save(model_path)
print(f"最佳分類器已保存到: {model_path}")

print("\n=== 情感分析系統優化完成 ===")
print(f"最終性能提升: {best_accuracy:.3f} (基準線可能因隨機性而異)")
print("優化策略建議: 根據數據量和計算資源選擇合適的優化器")