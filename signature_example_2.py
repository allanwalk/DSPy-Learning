"""
DSPy Signature 範例 2：文檔處理與知識抽取系統
展示複雜類型解析和多模態 Signature 的實際應用
"""

import dspy
from typing import List, Dict, Optional
from pydantic import BaseModel
from datetime import datetime

# 配置語言模型
dspy.configure(lm=dspy.LM('openai/gpt-4o-mini'))

print("=== DSPy Signature 範例 2：文檔處理與知識抽取系統 ===\n")

# 定義複雜數據類型
class EntityInfo(BaseModel):
    name: str
    type: str  # 人物、組織、地點、時間等
    description: str

class DocumentMetadata(BaseModel):
    title: str
    author: Optional[str]
    publish_date: Optional[str]
    category: str
    language: str

# 1. 基礎文檔摘要（簡單 Signature）
print("1. 基礎文檔摘要")
print("-" * 40)

basic_summarizer = dspy.ChainOfThought('document -> summary')

sample_doc = """
人工智能技術發展報告

作者：李研究員
發布日期：2024年1月

近年來，人工智能技術在自然語言處理、計算機視覺和機器學習領域取得了重大突破。
GPT模型的出現革命性地改變了文本生成和理解的方式，而深度學習在圖像識別方面的準確率已經超越人類。
然而，AI技術的發展也帶來了隱私、安全和倫理等方面的挑戰，需要社會各界共同關注和解決。

未來，AI技術將更加普及，預計在醫療、教育、交通等領域將有更廣泛的應用。
"""

result1 = basic_summarizer(document=sample_doc)
print(f"原始文檔長度: {len(sample_doc)} 字符")
print(f"摘要: {result1.summary}")
print(f"推理過程: {result1.reasoning}")
print()

# 2. 結構化信息抽取（複雜類別式 Signature）
print("2. 結構化信息抽取")
print("-" * 40)

class DocumentAnalysis(dspy.Signature):
    """從文檔中抽取結構化信息，包括元數據和關鍵實體"""
    
    raw_document: str = dspy.InputField(desc="原始文檔內容")
    metadata: DocumentMetadata = dspy.OutputField(desc="文檔元數據信息")
    key_entities: List[EntityInfo] = dspy.OutputField(desc="文檔中的重要實體列表")
    main_topics: List[str] = dspy.OutputField(desc="文檔主要話題，最多5個")
    sentiment_analysis: Dict[str, float] = dspy.OutputField(
        desc="情感分析結果，包含positive, negative, neutral的分數"
    )

structured_analyzer = dspy.ChainOfThought(DocumentAnalysis)
result2 = structured_analyzer(raw_document=sample_doc)

print(f"文檔元數據:")
print(f"  標題: {result2.metadata.title}")
print(f"  作者: {result2.metadata.author}")
print(f"  發布日期: {result2.metadata.publish_date}")
print(f"  類別: {result2.metadata.category}")
print(f"  語言: {result2.metadata.language}")
print()

print(f"關鍵實體:")
for entity in result2.key_entities:
    print(f"  - {entity.name} ({entity.type}): {entity.description}")
print()

print(f"主要話題: {', '.join(result2.main_topics)}")
print(f"情感分析: {result2.sentiment_analysis}")
print()

# 3. 多文檔比較分析（多輸入複雜 Signature）
print("3. 多文檔比較分析")
print("-" * 40)

class DocumentComparison(dspy.Signature):
    """比較兩個文檔的相似性和差異"""
    
    document1: str = dspy.InputField(desc="第一個文檔")
    document2: str = dspy.InputField(desc="第二個文檔")
    similarity_score: float = dspy.OutputField(desc="相似度分數 0.0-1.0")
    common_topics: List[str] = dspy.OutputField(desc="共同話題列表")
    unique_aspects: Dict[str, List[str]] = dspy.OutputField(
        desc="每個文檔的獨特方面，格式：{'doc1': [...], 'doc2': [...]}"
    )
    recommendation: str = dspy.OutputField(desc="基於比較結果的建議或結論")

doc2 = """
機器學習應用前景分析

隨著計算能力的提升和大數據的普及，機器學習技術正在各行業中找到新的應用場景。
在金融領域，ML用於風險評估和詐騙檢測；在醫療領域，ML協助診斷和藥物發現；
在零售業，ML優化供應鏈和個性化推薦。

儘管前景光明，但機器學習的實施仍面臨數據品質、模型解釋性和計算資源等挑戰。
企業需要建立完善的數據基礎設施和培養相關人才來充分利用ML技術的潛力。
"""

comparator = dspy.ChainOfThought(DocumentComparison)
result3 = comparator(document1=sample_doc, document2=doc2)

print(f"相似度分數: {result3.similarity_score}")
print(f"共同話題: {', '.join(result3.common_topics)}")
print(f"文檔1獨特方面: {result3.unique_aspects.get('doc1', [])}")
print(f"文檔2獨特方面: {result3.unique_aspects.get('doc2', [])}")
print(f"建議: {result3.recommendation}")
print()

# 4. 問答系統（檢索增強生成示例）
print("4. 基於文檔的問答系統")
print("-" * 40)

class DocumentQA(dspy.Signature):
    """基於提供的文檔回答問題"""
    
    context: str = dspy.InputField(desc="相關文檔內容作為上下文")
    question: str = dspy.InputField(desc="用戶提出的問題")
    answer: str = dspy.OutputField(desc="基於上下文的詳細回答")
    confidence: float = dspy.OutputField(desc="回答的信心度")
    source_quotes: List[str] = dspy.OutputField(desc="支持答案的原文引用")

qa_system = dspy.ChainOfThought(DocumentQA)

question = "AI技術在哪些領域有應用前景？"
combined_context = sample_doc + "\n\n" + doc2

result4 = qa_system(context=combined_context, question=question)

print(f"問題: {question}")
print(f"回答: {result4.answer}")
print(f"信心度: {result4.confidence}")
print(f"引用來源:")
for i, quote in enumerate(result4.source_quotes, 1):
    print(f"  {i}. \"{quote}\"")
print(f"推理過程: {result4.reasoning}")