"""
DSPy Module 範例 1：智能客服系統
展示多個內建模組的組合使用，包括意圖識別、情感分析、回應生成等
"""

import dspy
from typing import Literal, List, Dict
from datetime import datetime

# 配置語言模型
dspy.configure(lm=dspy.LM('openai/gpt-4o-mini'))

print("=== DSPy Module 範例 1：智能客服系統 ===\n")

# 1. 基礎模組：意圖識別
print("1. 意圖識別模組 (dspy.Predict)")
print("-" * 50)

class IntentDetection(dspy.Signature):
    """識別用戶查詢的意圖類別"""
    user_message: str = dspy.InputField(desc="用戶的問題或請求")
    intent: Literal['查詢訂單', '退款申請', '產品諮詢', '技術支援', '投訴建議', '其他'] = dspy.OutputField()
    confidence: float = dspy.OutputField(desc="意圖識別的信心度 0.0-1.0")

intent_detector = dspy.Predict(IntentDetection)

test_messages = [
    "我想知道我的訂單什麼時候會到",
    "這個產品有什麼顏色可以選擇？", 
    "我要退貨，產品有問題",
    "網站登入不了，一直顯示錯誤"
]

for message in test_messages:
    result = intent_detector(user_message=message)
    print(f"用戶: {message}")
    print(f"意圖: {result.intent} (信心度: {result.confidence:.2f})")
    print()

# 2. 思維鏈模組：情感分析
print("2. 情感分析模組 (dspy.ChainOfThought)")
print("-" * 50)

class SentimentAnalysis(dspy.Signature):
    """分析用戶消息的情感狀態"""
    message: str = dspy.InputField()
    sentiment: Literal['正面', '負面', '中性'] = dspy.OutputField()
    urgency: Literal['高', '中', '低'] = dspy.OutputField(desc="客服響應緊急程度")
    emotion_keywords: List[str] = dspy.OutputField(desc="關鍵情感詞彙")

sentiment_analyzer = dspy.ChainOfThought(SentimentAnalysis)

urgent_messages = [
    "你們的服務太差了！我等了一個小時都沒人理我！",
    "謝謝你們的幫助，問題解決了",
    "請問這個產品的保固期是多久？"
]

for message in urgent_messages:
    result = sentiment_analyzer(message=message)
    print(f"消息: {message}")
    print(f"情感: {result.sentiment} | 緊急程度: {result.urgency}")
    print(f"關鍵詞: {', '.join(result.emotion_keywords)}")
    print(f"分析推理: {result.reasoning}")
    print()

# 3. 多鏈比較模組：複雜問題解答
print("3. 複雜問題解答 (dspy.MultiChainComparison)")
print("-" * 50)

complex_qa = dspy.MultiChainComparison('question, context -> detailed_answer')

context = """
公司政策：
- 退款政策：購買後30天內可無條件退款
- 運送政策：市區24小時內送達，郊區48小時內送達  
- 保固政策：電子產品提供1年保固，服飾類產品不提供保固
- 客服時間：週一至週五 9:00-18:00，週末 10:00-16:00
"""

complex_question = "如果我在週末買了一個電子產品，但發現有瑕疵，我該怎麼處理？"

result = complex_qa(question=complex_question, context=context)
print(f"問題: {complex_question}")
print(f"詳細回答: {result.detailed_answer}")
print(f"比較推理: {result.rationale}")
print()

# 4. ReAct代理：工具使用
print("4. 智能查詢代理 (dspy.ReAct)")
print("-" * 50)

def check_order_status(order_id: str) -> str:
    """模擬訂單狀態查詢"""
    mock_orders = {
        "ORD001": "已出貨，預計明天送達",
        "ORD002": "處理中，預計3天內出貨", 
        "ORD003": "已送達"
    }
    return mock_orders.get(order_id, "找不到該訂單")

def calculate_refund(order_id: str, reason: str) -> str:
    """模擬退款計算"""
    base_amount = 1000
    if "品質問題" in reason:
        return f"訂單{order_id}可全額退款 ${base_amount}"
    elif "不喜歡" in reason:
        return f"訂單{order_id}扣除手續費後退款 ${base_amount * 0.9}"
    else:
        return f"訂單{order_id}需人工審核退款條件"

def search_faq(keyword: str) -> str:
    """搜索常見問題"""
    faq_db = {
        "運費": "市區免運費，郊區運費$50",
        "保固": "電子產品1年保固，非人為損壞免費維修",
        "退換": "30天內可退換貨，需保持商品完整"
    }
    for key, value in faq_db.items():
        if keyword in key:
            return value
    return "未找到相關FAQ"

# 創建ReAct代理
react_agent = dspy.ReAct(
    "user_query -> answer", 
    tools=[check_order_status, calculate_refund, search_faq]
)

agent_queries = [
    "幫我查詢訂單ORD001的狀態",
    "我想退貨訂單ORD002，因為品質有問題",
    "請告訴我你們的保固政策"
]

for query in agent_queries:
    print(f"查詢: {query}")
    result = react_agent(user_query=query)
    print(f"回答: {result.answer}")
    print()

# 5. 並行處理：同時進行多項分析
print("5. 並行分析模組 (dspy.Parallel)")
print("-" * 50)

# 定義要並行執行的任務
parallel_tasks = [
    dspy.Predict('message -> intent: str'),
    dspy.Predict('message -> sentiment: str'), 
    dspy.Predict('message -> urgency_level: int')
]

parallel_processor = dspy.Parallel(parallel_tasks)

test_message = "我的訂單已經延遲三天了，什麼時候才能收到？我很著急！"

results = parallel_processor(message=test_message)
print(f"消息: {test_message}")
print("並行分析結果:")
for i, result in enumerate(results):
    task_type = ['意圖', '情感', '緊急度'][i]
    print(f"  {task_type}: {list(result.__dict__.values())[0]}")

print("\n=== 智能客服系統演示完成 ===")