● DSPy 解講：第二部分 - Modules（模組）：功能實現

  2.1 DSPy模組核心概念

  什麼是DSPy Module？

  DSPy Module是使用語言模型的程序建構塊，每個模組：

  1. 抽象提示技術：將複雜的提示策略封裝成可復用的組件
  2. 具備可學習參數：包含提示片段和LM權重，可被優化器調整
  3. 支援任意Signature：同一個模組可處理不同的任務規範
  4. 可組合性：多個模組可組合成複雜的程序

  與PyTorch NN模組的類比

  | 特徵   | PyTorch NN Module | DSPy Module  |
  |------|-------------------|--------------|
  | 基本單元 | 神經網絡層             | LM調用封裝       |
  | 參數   | 權重和偏置             | 提示和示例        |
  | 前向傳播 | forward() 方法      | forward() 方法 |
  | 可學習性 | 梯度下降              | 提示優化         |
  | 組合性  | 層級堆疊              | 模組管道         |

  2.2 模組使用的三步驟

  標準工作流程

  # 1. 聲明（Declaration）：用Signature定義模組
  module = dspy.Predict('question -> answer')

  # 2. 調用（Invocation）：傳入輸入參數
  response = module(question="什麼是機器學習？")

  # 3. 提取（Extraction）：獲取輸出結果
  print(response.answer)

  配置參數

  模組聲明時可傳入配置參數：

  # 請求多個完成結果
  classifier = dspy.ChainOfThought('sentence -> sentiment: bool', n=5)        

  # 設置溫度參數
  creative_writer = dspy.Predict('topic -> story', temperature=0.9)

  # 限制輸出長度
  summarizer = dspy.ChainOfThought('document -> summary', max_len=100)        

  2.3 核心內建模組詳解

  1. dspy.Predict - 基礎預測器

  最基本的DSPy模組，直接將Signature轉換為LM調用：

  import dspy

  # 基本使用
  predictor = dspy.Predict('context, question -> answer')
  result = predictor(
      context="蘋果是一種水果，含有維生素C",
      question="蘋果有什麼營養價值？"
  )
  print(result.answer)

  特點：
  - 不修改Signature
  - 處理所有形式的學習（指令存儲、示例和LM更新）
  - 是其他模組的基礎

  2. dspy.ChainOfThought - 思維鏈推理

  自動添加推理步驟，讓LM在給出最終答案前進行逐步思考：

  # ChainOfThought 會自動添加 'reasoning' 字段
  cot = dspy.ChainOfThought('question -> answer')
  result = cot(question="如果一個正方形的面積是25，它的周長是多少？")

  print(f"推理過程: {result.reasoning}")
  print(f"答案: {result.answer}")

  工作原理：
  # 原始Signature: question -> answer
  # ChainOfThought轉換為: question -> reasoning, answer

  3. dspy.ProgramOfThought - 程序化思維

  讓LM生成可執行程序來解決問題：

  pot = dspy.ProgramOfThought('math_problem -> answer: float')
  result = pot(math_problem="計算 (15 * 8) + (22 / 2) - 7 的結果")

  print(f"生成的代碼: {result.code}")
  print(f"執行結果: {result.answer}")

  適用場景：
  - 數學計算
  - 邏輯推理
  - 數據處理

  4. dspy.ReAct - 工具使用代理

  結合推理與行動，可使用外部工具來完成任務：

  def search_wiki(query: str) -> str:
      """模擬維基百科搜索"""
      # 實際實現會調用真實搜索API
      return f"關於{query}的搜索結果..."

  def calculate(expression: str) -> float:
      """安全的數學計算"""
      return eval(expression)

  # 創建ReAct代理
  react = dspy.ReAct("question -> answer", tools=[search_wiki, calculate])    

  result = react(question="台北101的高度是多少米？")
  print(result.answer)

  5. dspy.MultiChainComparison - 多鏈比較

  生成多個推理路徑並選擇最佳答案：

  mcc = dspy.MultiChainComparison('complex_question -> answer')
  result = mcc(complex_question="氣候變化對全球經濟的長期影響是什麼？")       

  print(f"最終答案: {result.answer}")
  print(f"比較過程: {result.rationale}")

  2.4 函數式模組

  dspy.majority - 投票機制

  # 先生成多個預測
  predictions = []
  classifier = dspy.Predict('text -> category')

  texts = ["這是一條好消息", "今天天氣不錯", "我很開心"]

  for text in texts:
      pred = classifier(text=text)
      predictions.append(pred)

  # 使用majority進行投票
  final_result = dspy.majority(predictions)
  print(final_result.category)

  2.5 實際應用範例

  範例1：數學推理

  math_solver = dspy.ChainOfThought("question -> answer: float")
  result = math_solver(question="兩個骰子擲出的點數和為2的機率是多少？")      

  print(f"推理: {result.reasoning}")
  print(f"答案: {result.answer}")

  範例2：檢索增強生成（RAG）

  def search(query: str) -> list[str]:
      """模擬文檔檢索"""
      # 實際實現會調用向量數據庫
      results = [
          "文檔1: 關於查詢的相關信息...",
          "文檔2: 更多相關內容...",
          "文檔3: 補充信息..."
      ]
      return results

  rag = dspy.ChainOfThought('context, question -> response')
  question = "什麼是機器學習？"
  context = search(question)

  result = rag(context=context, question=question)
  print(result.response)

  範例3：分類任務

  from typing import Literal

  class NewsClassification(dspy.Signature):
      """新聞文章分類"""
      article: str = dspy.InputField()
      category: Literal['政治', '經濟', '科技', '娛樂', '體育'] =
  dspy.OutputField()
      confidence: float = dspy.OutputField()

  classifier = dspy.Predict(NewsClassification)
  result = classifier(article="OpenAI發布了新的GPT模型，在多項基準測試中表    
  現優異...")

  print(f"分類: {result.category}")
  print(f"信心度: {result.confidence}")

  2.6 自定義模組開發

  基本結構

  class CustomModule(dspy.Module):
      def __init__(self, **kwargs):
          super().__init__()
          # 初始化子模組
          self.sub_module = dspy.ChainOfThought('input -> output')

      def forward(self, **kwargs):
          # 實現前向邏輯
          result = self.sub_module(**kwargs)
          return result

  實際範例：多跳搜索

  class MultiHopSearch(dspy.Module):
      def __init__(self, num_hops=3):
          super().__init__()
          self.num_hops = num_hops
          self.generate_query = dspy.ChainOfThought('claim, notes ->
  query')
          self.update_notes = dspy.ChainOfThought('claim, notes, context      
  -> new_notes: list[str]')

      def forward(self, claim: str) -> dspy.Prediction:
          notes = []

          for hop in range(self.num_hops):
              # 生成搜索查詢
              query_result = self.generate_query(claim=claim, notes=notes)    
              query = query_result.query

              # 模擬搜索（實際會調用搜索API）
              context = self.search(query)

              # 更新筆記
              update_result = self.update_notes(claim=claim, notes=notes,     
  context=context)
              notes.extend(update_result.new_notes)

          return dspy.Prediction(final_notes=notes)

      def search(self, query: str) -> str:
          """模擬搜索功能"""
          return f"關於'{query}'的搜索結果..."

  # 使用自定義模組
  searcher = MultiHopSearch(num_hops=2)
  result = searcher(claim="蘋果公司的創始人是誰？")
  print(result.final_notes)

  2.7 模組組合與管道構建

  序列組合

  class DocumentProcessor(dspy.Module):
      def __init__(self):
          super().__init__()
          self.extractor = dspy.ChainOfThought('document -> key_points:       
  list[str]')
          self.summarizer = dspy.ChainOfThought('key_points: list[str] ->     
  summary')
          self.classifier = dspy.Predict('summary -> category, urgency:       
  int')

      def forward(self, document: str):
          # 步驟1：提取關鍵點
          points = self.extractor(document=document)

          # 步驟2：生成摘要
          summary = self.summarizer(key_points=points.key_points)

          # 步驟3：分類和評估緊急程度
          classification = self.classifier(summary=summary.summary)

          return dspy.Prediction(
              key_points=points.key_points,
              summary=summary.summary,
              category=classification.category,
              urgency=classification.urgency
          )

  processor = DocumentProcessor()
  result = processor(document="緊急：系統出現嚴重漏洞...")

  並行組合

  class ParallelAnalysis(dspy.Module):
      def __init__(self):
          super().__init__()
          self.sentiment_analyzer = dspy.Predict('text -> sentiment:
  bool')
          self.topic_classifier = dspy.Predict('text -> topic')
          self.entity_extractor = dspy.ChainOfThought('text -> entities:      
  list[str]')

      def forward(self, text: str):
          # 並行執行多個分析任務
          sentiment = self.sentiment_analyzer(text=text)
          topic = self.topic_classifier(text=text)
          entities = self.entity_extractor(text=text)

          return dspy.Prediction(
              sentiment=sentiment.sentiment,
              topic=topic.topic,
              entities=entities.entities
          )

  2.8 輸出格式與訪問模式

  基本輸出訪問

  result = dspy.ChainOfThought('question ->
  answer')(question="什麼是AI？")

  # 訪問單個字段
  print(result.answer)
  print(result.reasoning)

  # 訪問所有輸出
  print(result.__dict__)

  多完成結果

  classifier = dspy.ChainOfThought('text -> category', n=3)
  result = classifier(text="這是一個測試文本")

  # 訪問所有完成結果
  for i, completion in enumerate(result.completions):
      print(f"完成結果 {i+1}: {completion.category}")

  # 訪問特定完成結果的字段
  print("第一個結果的推理:", result.completions[0].reasoning)

  # 訪問字段的所有完成結果
  print("所有分類結果:", result.completions.category)

  2.9 LM使用追蹤

  啟用使用追蹤

  import dspy

  # 配置追蹤
  dspy.settings.configure(
      lm=dspy.LM("openai/gpt-4o-mini", cache=False),
      track_usage=True
  )

  class AnalysisProgram(dspy.Module):
      def __init__(self):
          super().__init__()
          self.step1 = dspy.ChainOfThought("text -> summary")
          self.step2 = dspy.Predict("summary -> category")

      def __call__(self, text: str):
          summary = self.step1(text=text)
          category = self.step2(summary=summary.summary)
          return category

  program = AnalysisProgram()
  result = program(text="這是一段很長的文本內容...")

  # 檢查使用統計
  usage = result.get_lm_usage()
  print(f"Token使用統計: {usage}")

  快取對使用統計的影響

  # 啟用快取
  dspy.settings.configure(
      lm=dspy.LM("openai/gpt-4o-mini", cache=True),
      track_usage=True
  )

  # 第一次調用 - 會統計使用量
  result1 = program(text="什麼是機器學習？")
  print("第一次使用:", result1.get_lm_usage())

  # 第二次相同調用 - 使用快取，統計為空
  result2 = program(text="什麼是機器學習？")
  print("第二次使用:", result2.get_lm_usage())  # 空字典 {}

  ---
  ✅ 第二部分已完成：Modules（模組）- 功能實現

  已經完成了DSPy Modules的詳細解講，涵蓋了：
  - 模組核心概念與PyTorch的類比
  - 標準三步驟工作流程
  - 五大核心內建模組詳解
  - 函數式模組
  - 實際應用範例
  - 自定義模組開發
  - 模組組合與管道構建
  - 輸出格式與LM使用追蹤

  請確認第二部分的內容是否滿足您的需求，確認後我將繼續進行第三部分：Optimi    
  zers（優化器）- 性能提升的撰寫。

  ● DSPy Modules 完整清單與範例

  DSPy Modules 完整清單

  基於DSPy源碼分析，以下是所有可用的DSPy模組：

  🔧 核心預測模組 (Core Prediction Modules)

  dspy.Predict              # 基礎預測器
  dspy.ChainOfThought       # 思維鏈推理
  dspy.ProgramOfThought     # 程序化思維
  dspy.ReAct                # 推理與行動代理
  dspy.CodeAct              # 代碼執行代理
  dspy.MultiChainComparison # 多鏈比較
  dspy.Refine               # 輸出細化
  dspy.BestOfN              # N選最優
  dspy.Parallel             # 並行處理
  dspy.KNN                  # K近鄰預測

  🎯 聚合與投票模組 (Aggregation Modules)

  dspy.majority             # 多數決投票（函數式）

  🛠️ 工具與輔助模組 (Tools & Utilities)

  dspy.Tool                 # 工具定義基類
  dspy.PythonInterpreter    # Python解釋器
  dspy.Adapter              # 適配器基類
  dspy.ChatAdapter          # 對話適配器
  dspy.JSONAdapter          # JSON適配器
  dspy.XMLAdapter           # XML適配器
  dspy.TwoStepAdapter       # 兩步適配器

  📊 評估模組 (Evaluation Modules)

  dspy.Evaluate             # 評估框架

  🗄️ 檢索模組 (Retrieval Modules)

  dspy.ColBERTv2            # ColBERT檢索
  dspy.Embeddings           # 嵌入向量檢索

  🔀 優化器模組 (Optimizer Modules - 在teleprompt中)

  dspy.BootstrapFewShot
  dspy.BootstrapFewShotWithRandomSearch
  dspy.BootstrapFinetune
  dspy.LabeledFewShot
  dspy.MIPROv2
  dspy.COPRO
  dspy.GEPA
  dspy.Ensemble
  # ... 等更多優化器
  