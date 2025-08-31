"""
DSPy Signature 範例 1：從簡單到複雜的情感分析系統
展示內聯式和類別式 Signature 的使用差異
"""

import dspy
from typing import Literal

# 配置語言模型
dspy.configure(lm=dspy.LM('openai/gpt-4o-mini'))

print("=== DSPy Signature 範例 1：情感分析系統 ===\n")

# 1. 簡單內聯式 Signature
print("1. 基本情感分析（內聯式 Signature）")
print("-" * 40)

simple_classifier = dspy.Predict('text -> sentiment: bool')
text1 = "這部電影真的很棒，我非常喜歡！"

result1 = simple_classifier(text=text1)
print(f"文本: {text1}")
print(f"情感(True=正面, False=負面): {result1.sentiment}")
print()

# 2. 帶指令的 Signature
print("2. 帶指令的情感分析")
print("-" * 40)

instructed_classifier = dspy.Predict(
    dspy.Signature(
        "review -> sentiment: bool",
        instructions="分析產品評論的情感。如果評論表達滿意、喜歡或推薦，返回True；如果表達不滿、批評或不推薦，返回False。"
    )
)

text2 = "這個產品品質一般，但價格還算合理"
result2 = instructed_classifier(review=text2)
print(f"評論: {text2}")
print(f"情感: {result2.sentiment}")
print()

# 3. 複雜類別式 Signature
print("3. 詳細情感分析（類別式 Signature）")
print("-" * 40)

class DetailedSentimentAnalysis(dspy.Signature):
    """詳細的情感分析，包含多維度評估"""
    
    text: str = dspy.InputField(desc="需要分析的文本內容")
    primary_emotion: Literal['喜悅', '悲傷', '憤怒', '恐懼', '驚訝', '厭惡', '中性'] = dspy.OutputField(
        desc="文本表達的主要情感類別"
    )
    intensity: Literal['強烈', '中等', '輕微'] = dspy.OutputField(desc="情感強度等級")
    confidence: float = dspy.OutputField(desc="分析信心度，範圍0.0-1.0")
    keywords: list[str] = dspy.OutputField(desc="影響情感判斷的關鍵詞")

detailed_classifier = dspy.ChainOfThought(DetailedSentimentAnalysis)

text3 = "我對這次的服務體驗感到極度失望，完全浪費了我的時間和金錢！"
result3 = detailed_classifier(text=text3)

print(f"文本: {text3}")
print(f"主要情感: {result3.primary_emotion}")
print(f"強度: {result3.intensity}")
print(f"信心度: {result3.confidence}")
print(f"關鍵詞: {result3.keywords}")
print(f"推理過程: {result3.reasoning}")
print()

# 4. 多輸入 Signature 範例
print("4. 情感比較分析（多輸入）")
print("-" * 40)

comparison_analyzer = dspy.ChainOfThought('text1, text2 -> comparison: str, winner: int')

text_a = "這家餐廳的食物還不錯"
text_b = "這家餐廳的食物太糟糕了"

result4 = comparison_analyzer(text1=text_a, text2=text_b)
print(f"文本A: {text_a}")
print(f"文本B: {text_b}")
print(f"比較分析: {result4.comparison}")
print(f"更正面的是: 文本{'A' if result4.winner == 1 else 'B'}")
print(f"推理: {result4.reasoning}")