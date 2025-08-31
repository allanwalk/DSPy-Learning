"""
DSPy Optimizer 範例 2：RAG問答系統優化
展示複雜多模組系統的優化，包含檢索、推理、答案生成的端到端優化
"""

import dspy
import random
import json
from typing import List, Dict
from datetime import datetime

# 配置語言模型
dspy.configure(lm=dspy.LM('openai/gpt-4o-mini'))

print("=== DSPy Optimizer 範例 2：RAG問答系統優化 ===\n")

# 1. 構建模擬知識庫和檢索系統
print("1. 構建模擬知識庫")
print("-" * 50)

# 模擬技術文檔知識庫
knowledge_base = {
    "python_basics": [
        "Python是一種高級程式語言，以其簡潔的語法和強大的功能著稱。",
        "Python支持多種程式設計范式，包括物件導向、函數式和程序式程式設計。",
        "Python擁有豐富的標準庫，被稱為'自帶電池'的語言。"
    ],
    "machine_learning": [
        "機器學習是人工智能的一個分支，讓計算機能從數據中學習模式。",
        "常見的機器學習算法包括線性回歸、決策樹、神經網絡和支持向量機。",
        "機器學習分為監督學習、無監督學習和強化學習三大類別。"
    ],
    "web_development": [
        "Web開發分為前端開發和後端開發，前端處理用戶界面，後端處理伺服器邏輯。",
        "流行的Web框架包括React、Vue.js（前端）和Django、Flask（後端）。",
        "RESTful API是現代Web應用的標準通信方式。"
    ],
    "data_science": [
        "數據科學結合統計學、程式設計和領域知識來從數據中提取洞察。",
        "數據科學的工作流程包括數據收集、清理、探索、建模和可視化。",
        "Python和R是數據科學領域最受歡迎的程式語言。"
    ],
    "database": [
        "關聯式數據庫使用SQL語言進行數據查詢和管理。",
        "NoSQL數據庫適合處理大量非結構化數據，如MongoDB、Redis。",
        "數據庫設計需要考慮正規化、索引優化和查詢效率。"
    ]
}

# 模擬向量搜索功能
def mock_vector_search(query: str, k: int = 3) -> List[str]:
    """模擬向量搜索，返回最相關的文檔片段"""
    query_lower = query.lower()
    relevance_scores = []
    
    for topic, docs in knowledge_base.items():
        for doc in docs:
            score = 0
            # 簡單的關鍵詞匹配評分
            keywords = {
                'python': ['python', 'py', '程式', '語言'],
                'machine': ['機器學習', 'ml', 'ai', '人工智能', '算法'],
                'web': ['web', '網站', '前端', '後端', '開發'],
                'data': ['數據', 'data', '分析', '科學'],
                'database': ['數據庫', 'sql', 'mongodb', '查詢']
            }
            
            for category, words in keywords.items():
                if any(word in query_lower for word in words):
                    if any(word in doc.lower() for word in words):
                        score += 1
            
            relevance_scores.append((doc, score))
    
    # 按相關性排序並返回top-k
    relevant_docs = sorted(relevance_scores, key=lambda x: x[1], reverse=True)
    return [doc for doc, score in relevant_docs[:k]]

print("知識庫構建完成，包含以下主題:")
for topic in knowledge_base.keys():
    print(f"  - {topic}")
print(f"總計文檔數量: {sum(len(docs) for docs in knowledge_base.values())}")
print()

# 2. 構建RAG系統
print("2. 構建RAG問答系統")
print("-" * 50)

class RAGSystem(dspy.Module):
    """檢索增強生成問答系統"""
    
    def __init__(self, num_docs: int = 3):
        super().__init__()
        self.num_docs = num_docs
        
        # 查詢重寫模組
        self.query_rewriter = dspy.ChainOfThought(
            'original_question -> optimized_query'
        )
        
        # 答案生成模組
        self.answer_generator = dspy.ChainOfThought(
            'context, question -> answer, confidence: float'
        )
        
        # 答案精煉模組
        self.answer_refiner = dspy.Refine(
            'question, initial_answer, additional_context -> refined_answer'
        )
    
    def retrieve(self, query: str) -> List[str]:
        """檢索相關文檔"""
        return mock_vector_search(query, k=self.num_docs)
    
    def forward(self, question: str):
        # 步驟1：查詢重寫
        rewritten = self.query_rewriter(original_question=question)
        optimized_query = rewritten.optimized_query
        
        # 步驟2：檢索相關文檔
        retrieved_docs = self.retrieve(optimized_query)
        context = "\n".join(f"文檔{i+1}: {doc}" for i, doc in enumerate(retrieved_docs))
        
        # 步驟3：生成初始答案
        initial_answer = self.answer_generator(context=context, question=question)
        
        # 步驟4：答案精煉（使用額外檢索）
        additional_context = "\n".join(self.retrieve(initial_answer.answer))
        refined = self.answer_refiner(
            question=question,
            initial_answer=initial_answer.answer,
            additional_context=additional_context
        )
        
        return dspy.Prediction(
            optimized_query=optimized_query,
            retrieved_context=context,
            initial_answer=initial_answer.answer,
            final_answer=refined.refined_answer,
            confidence=initial_answer.confidence,
            reasoning=initial_answer.reasoning
        )

# 初始化RAG系統
rag_system = RAGSystem(num_docs=3)
print("RAG系統初始化完成")
print()

# 3. 準備訓練和評估數據
print("3. 準備問答數據集")
print("-" * 50)

# 創建問答數據集
qa_dataset = [
    {
        "question": "Python有什麼特點？",
        "answer": "Python是高級程式語言，語法簡潔，支持多種程式設計范式，擁有豐富的標準庫"
    },
    {
        "question": "什麼是機器學習？",
        "answer": "機器學習是人工智能分支，讓計算機從數據中學習模式，包括監督、無監督和強化學習"
    },
    {
        "question": "Web開發包含哪些部分？",
        "answer": "Web開發分為前端和後端，使用各種框架如React、Django，通過RESTful API通信"
    },
    {
        "question": "數據科學的工作流程是什麼？",
        "answer": "數據科學包括數據收集、清理、探索、建模和可視化，主要使用Python和R"
    },
    {
        "question": "SQL和NoSQL數據庫有什麼區別？",
        "answer": "SQL數據庫是關聯式的，NoSQL適合非結構化數據，選擇取決於數據類型和需求"
    },
    {
        "question": "如何學習Python程式設計？",
        "answer": "學習Python需要掌握基礎語法，理解物件導向概念，多做實際項目練習"
    },
    {
        "question": "機器學習有哪些常用算法？",
        "answer": "常用算法包括線性回歸、決策樹、神經網絡、支持向量機等，適用於不同問題"
    },
    {
        "question": "如何設計數據庫？",
        "answer": "數據庫設計需要考慮正規化、建立適當索引、優化查詢性能"
    }
]

# 轉換為DSPy Example格式
dataset = [dspy.Example(question=qa['question'], answer=qa['answer']) for qa in qa_dataset]
random.shuffle(dataset)

# 分割數據集
train_size = 5
trainset = dataset[:train_size]
devset = dataset[train_size:]

print(f"訓練集大小: {len(trainset)}")
print(f"驗證集大小: {len(devset)}")
print()

# 4. 定義評估指標
print("4. 定義RAG評估指標")
print("-" * 50)

def rag_accuracy_metric(example, pred, trace=None):
    """基於關鍵詞匹配的準確性評估"""
    if not hasattr(pred, 'final_answer') or not pred.final_answer:
        return 0.0
    
    pred_answer = pred.final_answer.lower()
    true_answer = example.answer.lower()
    
    # 提取關鍵詞
    import re
    pred_words = set(re.findall(r'\b\w+\b', pred_answer))
    true_words = set(re.findall(r'\b\w+\b', true_answer))
    
    # 計算重疊度
    if not pred_words or not true_words:
        return 0.0
    
    intersection = len(pred_words & true_words)
    union = len(pred_words | true_words)
    
    return intersection / union

def rag_semantic_score(example, pred, trace=None):
    """語義相似性評分（簡化版）"""
    base_score = rag_accuracy_metric(example, pred, trace)
    
    # 如果答案包含原問題的關鍵概念，加分
    question_lower = example.question.lower()
    answer_lower = pred.final_answer.lower() if hasattr(pred, 'final_answer') else ""
    
    bonus = 0.0
    key_concepts = ['python', '機器學習', 'web', '數據', '數據庫']
    for concept in key_concepts:
        if concept in question_lower and concept in answer_lower:
            bonus += 0.1
    
    return min(1.0, base_score + bonus)

# 測試基礎RAG系統
print("測試基礎RAG系統:")
test_question = "Python有什麼優勢？"
base_result = rag_system(question=test_question)
print(f"問題: {test_question}")
print(f"優化查詢: {base_result.optimized_query}")
print(f"檢索上下文: {base_result.retrieved_context[:100]}...")
print(f"最終答案: {base_result.final_answer}")
print(f"信心度: {base_result.confidence}")
print()

# 5. 優化器1：BootstrapFewShot優化
print("5. 優化器1：BootstrapFewShot - RAG系統優化")
print("-" * 50)

from dspy.teleprompt import BootstrapFewShot

bootstrap_optimizer = BootstrapFewShot(
    metric=rag_semantic_score,
    max_bootstrapped_demos=2,  # RAG系統複雜，使用較少示例
    max_labeled_demos=1
)

print("開始BootstrapFewShot優化...")
bootstrap_rag = bootstrap_optimizer.compile(rag_system, trainset=trainset)

print("優化完成，測試效果:")
test_result = bootstrap_rag(question=test_question)
print(f"優化後答案: {test_result.final_answer}")
print(f"信心度: {test_result.confidence}")
print()

# 6. 優化器2：MIPROv2高級優化
print("6. 優化器2：MIPROv2 - 指令和示例聯合優化")
print("-" * 50)

from dspy.teleprompt import MIPROv2

mipro_optimizer = MIPROv2(
    metric=rag_semantic_score,
    auto="light",  # 使用輕量級配置
    num_threads=2,
    max_bootstrapped_demos=2,
    max_labeled_demos=1
)

print("開始MIPROv2優化（這需要較長時間）...")
try:
    mipro_rag = mipro_optimizer.compile(rag_system, trainset=trainset)
    print("MIPROv2優化完成")
    
    test_result = mipro_rag(question=test_question)
    print(f"MIPROv2優化後答案: {test_result.final_answer}")
    print(f"信心度: {test_result.confidence}")
    
except Exception as e:
    print(f"MIPROv2優化過程中出現問題: {e}")
    print("使用BootstrapFewShot結果作為備選")
    mipro_rag = bootstrap_rag

print()

# 7. 自定義高級優化策略
print("7. 自定義多階段優化策略")
print("-" * 50)

class MultiStageRAGOptimizer:
    """多階段RAG優化器"""
    
    def __init__(self, base_metric):
        self.metric = base_metric
        self.optimization_history = []
    
    def optimize(self, program, trainset):
        """執行多階段優化"""
        print("階段1: 查詢重寫優化...")
        
        # 階段1：單獨優化查詢重寫模組
        class QueryRewriteOnly(dspy.Module):
            def __init__(self, original_rag):
                super().__init__()
                self.query_rewriter = original_rag.query_rewriter
                
            def forward(self, question):
                return self.query_rewriter(original_question=question)
        
        query_optimizer = BootstrapFewShot(
            metric=lambda ex, pred, trace: 1.0 if pred.optimized_query else 0.0,
            max_bootstrapped_demos=2
        )
        
        query_only = QueryRewriteOnly(program)
        optimized_query_module = query_optimizer.compile(query_only, trainset=trainset)
        
        # 將優化的查詢模組整合回原系統
        program.query_rewriter = optimized_query_module.query_rewriter
        
        print("階段2: 答案生成優化...")
        
        # 階段2：優化整個系統
        stage2_optimizer = BootstrapFewShot(
            metric=self.metric,
            max_bootstrapped_demos=2
        )
        
        final_program = stage2_optimizer.compile(program, trainset=trainset)
        
        return final_program

# 執行多階段優化
multi_stage_optimizer = MultiStageRAGOptimizer(rag_semantic_score)
multi_stage_rag = multi_stage_optimizer.optimize(RAGSystem(), trainset)

print("多階段優化完成")
test_result = multi_stage_rag(question=test_question)
print(f"多階段優化答案: {test_result.final_answer}")
print()

# 8. 性能評估和比較
print("8. RAG系統性能評估")
print("-" * 50)

def evaluate_rag_system(rag_system, dataset, name):
    """評估RAG系統性能"""
    total_score = 0.0
    valid_predictions = 0
    
    for example in dataset:
        try:
            prediction = rag_system(question=example.question)
            score = rag_semantic_score(example, prediction)
            total_score += score
            valid_predictions += 1
        except Exception as e:
            print(f"評估 {name} 時出現錯誤: {e}")
            continue
    
    average_score = total_score / valid_predictions if valid_predictions > 0 else 0
    return average_score, valid_predictions

# 評估所有RAG系統
rag_systems = {
    "基礎RAG系統": rag_system,
    "BootstrapFewShot優化": bootstrap_rag,
    "MIPROv2優化": mipro_rag,
    "多階段優化": multi_stage_rag
}

print("在驗證集上的性能比較:")
print("=" * 70)

results = {}
for name, system in rag_systems.items():
    print(f"評估 {name}...")
    score, count = evaluate_rag_system(system, devset, name)
    results[name] = score
    print(f"{name:20}: {score:.3f} (有效預測: {count}/{len(devset)})")

best_system_name = max(results, key=results.get)
print(f"\n最佳RAG系統: {best_system_name} (分數: {results[best_system_name]:.3f})")
print()

# 9. 詳細案例分析
print("9. 詳細問答案例分析")
print("-" * 50)

best_system = rag_systems[best_system_name]
test_questions = [
    "如何開始學習機器學習？",
    "Python和其他程式語言比較有什麼優勢？",
    "Web開發需要掌握哪些技術？"
]

for i, question in enumerate(test_questions, 1):
    print(f"測試問題 {i}: {question}")
    result = best_system(question=question)
    
    print(f"  查詢優化: {result.optimized_query}")
    print(f"  檢索上下文: {result.retrieved_context[:150]}...")
    print(f"  最終答案: {result.final_answer}")
    print(f"  信心度: {result.confidence:.2f}")
    print(f"  推理過程: {result.reasoning[:100]}...")
    print()

# 10. 保存最佳RAG系統
print("10. 保存最佳RAG系統")
print("-" * 50)

model_timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
model_path = f"D:\工作\DSPy-Learning\best_rag_system_{model_timestamp}.json"

best_system.save(model_path)
print(f"最佳RAG系統已保存到: {model_path}")

# 保存優化結果報告
report = {
    "optimization_timestamp": model_timestamp,
    "best_system": best_system_name,
    "performance_scores": results,
    "dataset_info": {
        "train_size": len(trainset),
        "dev_size": len(devset),
        "knowledge_base_topics": list(knowledge_base.keys())
    }
}

report_path = f"D:\工作\DSPy-Learning\rag_optimization_report_{model_timestamp}.json"
with open(report_path, 'w', encoding='utf-8') as f:
    json.dump(report, f, ensure_ascii=False, indent=2)

print(f"優化報告已保存到: {report_path}")

print("\n=== RAG問答系統優化完成 ===")
print("主要成果:")
print(f"1. 構建了完整的RAG問答系統")
print(f"2. 實現了多種優化策略的比較")
print(f"3. 最佳系統: {best_system_name}")
print(f"4. 性能提升: {results[best_system_name]:.3f}")
print("5. 系統具備查詢重寫、多文檔檢索、答案精煉等完整功能")