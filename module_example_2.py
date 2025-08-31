"""
DSPy Module 範例 2：自定義學習助手模組
展示如何創建複雜的自定義模組，結合多種內建模組實現教學輔助功能
"""

import dspy
from typing import List, Dict, Literal
import json

# 配置語言模型
dspy.configure(lm=dspy.LM('openai/gpt-4o-mini'))

print("=== DSPy Module 範例 2：智能學習助手模組 ===\n")

# 定義復雜的自定義學習助手模組
class StudyAssistant(dspy.Module):
    """智能學習助手：提供概念解釋、習題生成、學習建議等功能"""
    
    def __init__(self):
        super().__init__()
        
        # 初始化各個子模組
        self.concept_explainer = dspy.ChainOfThought(
            'topic, difficulty_level -> explanation: str, key_points: list[str], examples: list[str]'
        )
        
        self.question_generator = dspy.ProgramOfThought(
            'topic, question_type, count: int -> questions: list[str], answers: list[str]'
        )
        
        self.learning_advisor = dspy.MultiChainComparison(
            'student_level, topic, performance: str -> study_plan: str, recommendations: list[str]'
        )
        
        self.concept_assessor = dspy.BestOfN(
            dspy.ChainOfThought('concept, answer -> score: int, feedback: str'),
            n=3
        )

    def explain_concept(self, topic: str, difficulty: str = "中級"):
        """概念解釋功能"""
        print(f"📚 概念解釋：{topic} (難度：{difficulty})")
        print("-" * 60)
        
        result = self.concept_explainer(
            topic=topic, 
            difficulty_level=difficulty
        )
        
        print(f"解釋：{result.explanation}")
        print(f"推理過程：{result.reasoning}")
        print(f"重點：")
        for i, point in enumerate(result.key_points, 1):
            print(f"  {i}. {point}")
        print(f"例子：")
        for i, example in enumerate(result.examples, 1):
            print(f"  {i}. {example}")
        print()
        
        return result

    def generate_practice(self, topic: str, question_type: str = "選擇題", count: int = 3):
        """習題生成功能"""
        print(f"✏️  習題生成：{topic} ({question_type} x{count})")
        print("-" * 60)
        
        result = self.question_generator(
            topic=topic,
            question_type=question_type,
            count=count
        )
        
        print("生成的習題：")
        for i, (question, answer) in enumerate(zip(result.questions, result.answers), 1):
            print(f"  問題 {i}：{question}")
            print(f"  答案 {i}：{answer}")
            print()
        
        return result

    def create_study_plan(self, student_level: str, topic: str, performance: str):
        """學習計劃制定"""
        print(f"📋 學習計劃：{topic} (學生水平：{student_level})")
        print("-" * 60)
        
        result = self.learning_advisor(
            student_level=student_level,
            topic=topic,
            performance=performance
        )
        
        print(f"學習計劃：{result.study_plan}")
        print(f"比較推理：{result.rationale}")
        print("建議：")
        for i, rec in enumerate(result.recommendations, 1):
            print(f"  {i}. {rec}")
        print()
        
        return result

    def assess_understanding(self, concept: str, student_answer: str):
        """理解程度評估"""
        print(f"📊 理解評估：{concept}")
        print("-" * 60)
        print(f"學生回答：{student_answer}")
        
        result = self.concept_assessor(concept=concept, answer=student_answer)
        
        print(f"評分：{result.score}/10")
        print(f"回饋：{result.feedback}")
        print(f"評估推理：{result.reasoning}")
        print()
        
        return result

    def comprehensive_tutoring(self, topic: str, student_level: str = "中級"):
        """綜合教學功能：整合所有子功能"""
        print(f"🎓 綜合教學模式：{topic}")
        print("=" * 70)
        
        # 步驟1：解釋概念
        explanation = self.explain_concept(topic, student_level)
        
        # 步驟2：生成練習題
        practice = self.generate_practice(topic, "應用題", 2)
        
        # 步驟3：模擬學生表現並制定計劃
        mock_performance = "理解基本概念但在應用題上有困難"
        study_plan = self.create_study_plan(student_level, topic, mock_performance)
        
        # 步驟4：評估理解（使用模擬學生答案）
        mock_answer = f"我認為{topic}主要是關於..."
        assessment = self.assess_understanding(topic, mock_answer)
        
        return {
            'explanation': explanation,
            'practice': practice,
            'study_plan': study_plan,
            'assessment': assessment
        }

# 使用學習助手模組
print("初始化智能學習助手...")
tutor = StudyAssistant()
print("助手初始化完成！\n")

# 範例1：單一功能測試
print("=== 範例1：機器學習概念解釋 ===")
ml_explanation = tutor.explain_concept("機器學習", "初級")

print("=== 範例2：數學習題生成 ===")
math_practice = tutor.generate_practice("二次方程式", "計算題", 2)

print("=== 範例3：學習計劃制定 ===")
study_plan = tutor.create_study_plan(
    student_level="初級",
    topic="Python程式設計", 
    performance="能理解基本語法但在迴圈和函數應用上較弱"
)

print("=== 範例4：理解程度評估 ===")
assessment = tutor.assess_understanding(
    concept="物件導向程式設計",
    student_answer="OOP就是把程式分成很多個class，每個class有自己的方法和屬性，可以繼承和多型"
)

# 範例5：綜合教學演示
print("=== 範例5：深度學習綜合教學 ===")
comprehensive_result = tutor.comprehensive_tutoring("深度學習", "中級")

print("\n=== 學習成效統計 ===")
print("本次教學包含：")
print("- 1個概念解釋")
print("- 2道練習題")  
print("- 1份學習計劃")
print("- 1次理解評估")
print("\n學習助手模組演示完成！")

# 額外展示：模組的保存和載入
print("\n=== 模組保存和載入演示 ===")
print("保存學習助手模組...")
tutor.save("D:\工作\DSPy-Learning\study_assistant.json")
print("模組已保存到 study_assistant.json")

# 載入模組
print("載入模組...")
new_tutor = StudyAssistant()
new_tutor.load("D:\工作\DSPy-Learning\study_assistant.json")
print("模組載入完成！")

# 測試載入的模組
print("測試載入的模組...")
loaded_test = new_tutor.explain_concept("神經網絡", "高級")
print("載入的模組運行正常！")