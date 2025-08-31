
● DSPy 解講：第一部分 - Signatures（簽名）：行為規範

  1.1 核心概念理解

  什麼是DSPy Signature？

  DSPy Signature 是一個聲明式的輸入/輸出行為規範，它定義了語言模型應該執行    
  什麼任務，而不是告訴模型如何執行。這是DSPy與傳統提示工程的根本差異。        

  傳統方式 vs DSPy Signature：
  # 傳統提示工程
  prompt = "請分析以下句子的情感：'這部電影很棒' 回答positive或negative"      

  # DSPy Signature方式
  signature = "sentence -> sentiment: bool"  # True表示正面，False表示負面    

  與傳統函數簽名的差異

  | 特徵   | 傳統函數簽名  | DSPy Signature |
  |------|---------|----------------|
  | 目的   | 描述函數介面  | 聲明並初始化LM行為     |
  | 語義性  | 變數名僅為識別 | 字段名具有語義意義      |
  | 執行   | 靜態描述    | 動態行為規範         |
  | 學習能力 | 不可學習    | 可被優化器調整        |

  1.2 Signature的語義重要性

  在DSPy中，字段名稱不只是標識符，更是語義角色的表達：

  # 這些是不同的語義概念
  "question -> answer"           # 問答任務
  "query -> response"           # 查詢回應
  "document -> summary"         # 文檔摘要
  "code -> explanation"         # 代碼解釋

  為什麼語義很重要？
  - LM能理解任務性質
  - 優化器能生成更好的提示
  - 代碼可讀性和維護性提升

  1.3 內聯式Signatures（Inline Signatures）

  基本語法

  內聯式簽名使用簡潔的字符串格式：

  # 基本格式：input_field -> output_field
  "question -> answer"

  # 帶類型：input_field: type -> output_field: type
  "sentence -> sentiment: bool"

  # 多輸入：input1, input2 -> output
  "context: list[str], question: str -> answer: str"

  # 多輸出：input -> output1, output2
  "question -> reasoning: str, answer: int"

  實際應用範例

  範例1：情感分析
  import dspy

  # 配置語言模型
  dspy.configure(lm=dspy.LM('openai/gpt-4o-mini'))

  # 定義分類器
  sentence = "這是一段充滿魅力且感人的旅程。"
  classify = dspy.Predict('sentence -> sentiment: bool')

  # 執行預測
  result = classify(sentence=sentence)
  print(f"情感分析結果：{result.sentiment}")  # True (正面)

  範例2：文檔摘要
  document =
  """21歲的李某為錘子隊出場7次，在上賽季歐聯杯資格賽對陣安道爾FC
  Lustrains的比賽中打進唯一進球。李某上賽季在英甲有兩次租借經歷，先後效力     
  布萊克浦和科爾切斯特聯。他為後者打進2球，但未能阻止球隊降級。已升級的泰     
  克斯隊與李某的合同長度尚未透露。"""

  summarize = dspy.ChainOfThought('document -> summary')
  response = summarize(document=document)

  print("摘要:", response.summary)
  print("推理過程:", response.reasoning)

  範例3：多選題推理
  # 複雜的多輸出簽名
  mcqa = dspy.ChainOfThought('question, choices: list[str] -> reasoning:      
  str, selection: int')

  question = "地球上最大的哺乳動物是什麼？"
  choices = ["大象", "藍鯨", "長頸鹿", "犀牛"]

  result = mcqa(question=question, choices=choices)
  print(f"推理: {result.reasoning}")
  print(f"選擇: {choices[result.selection]}")

  添加指令

  可以為簽名添加運行時指令：

  toxicity = dspy.Predict(
      dspy.Signature(
          "comment -> toxic: bool",

  instructions="如果評論包含侮辱、騷擾或諷刺貶低言論，則標記為'toxic'。"      
      )
  )

  result = toxicity(comment="你這個想法真是太蠢了")
  print(result.toxic)  # 可能返回 True

  1.4 類別式Signatures（Class-based Signatures）

  當任務較複雜時，需要更詳細的規範：

  基本結構

  class MySignature(dspy.Signature):
      """任務描述的文檔字符串"""

      input_field: type = dspy.InputField(desc="輸入字段描述")
      output_field: type = dspy.OutputField(desc="輸出字段約束")

  實際範例

  範例1：情感分類
  from typing import Literal

  class EmotionAnalysis(dspy.Signature):
      """分析文本的情感類別"""

      text: str = dspy.InputField(desc="待分析的文本內容")
      emotion: Literal['快樂', '悲傷', '憤怒', '恐懼', '驚訝', '厭惡'] =      
  dspy.OutputField(
          desc="文本表達的主要情感類別"
      )
      confidence: float = dspy.OutputField(desc="分類信心度，0-1之間")        

  # 使用
  classifier = dspy.Predict(EmotionAnalysis)
  result = classifier(text="我今天中了彩票，太開心了！")
  print(f"情感: {result.emotion}, 信心度: {result.confidence}")

  範例2：事實核查
  class FactCheck(dspy.Signature):
      """根據提供的上下文驗證文本的事實準確性"""

      context: str =
  dspy.InputField(desc="用作事實來源的上下文，這裡的事實被假定為真實")        
      statement: str = dspy.InputField(desc="需要驗證的陳述")
      is_factual: bool =
  dspy.OutputField(desc="陳述是否基於上下文事實準確")
      evidence: dict[str, list[str]] =
  dspy.OutputField(desc="支持結論的證據片段")

  # 實際使用
  context = """李某21歲，為錘子隊出場7次，在歐聯杯資格賽中進1球。他曾租借     
  到布萊克浦和科爾切斯特聯，為後者進2球但球隊仍然降級。"""

  statement = "李某為科爾切斯特聯進了3球"

  fact_checker = dspy.ChainOfThought(FactCheck)
  result = fact_checker(context=context, statement=statement)

  print(f"事實準確: {result.is_factual}")
  print(f"推理過程: {result.reasoning}")
  print(f"證據: {result.evidence}")

  1.5 多模態Signatures

  DSPy支持處理多種數據類型：

  class ImageClassification(dspy.Signature):
      """識別圖像中狗的品種"""

      image: dspy.Image = dspy.InputField(desc="包含狗的圖像")
      breed: str = dspy.OutputField(desc="狗的品種名稱")
      confidence: float = dspy.OutputField(desc="識別信心度")

  # 使用
  classifier = dspy.Predict(ImageClassification)
  image_url = "https://example.com/dog.jpg"
  result = classifier(image=dspy.Image.from_url(image_url))

  print(f"品種: {result.breed}")
  print(f"信心度: {result.confidence}")

  1.6 類型解析系統

  DSPy的簽名支持豐富的類型系統：

  支持的類型

  # 1. 基本類型
  "text: str -> score: int"
  "question: str -> is_valid: bool"
  "data: str -> probability: float"

  # 2. 容器類型
  "documents: list[str] -> summaries: list[str]"
  "query: str -> results: dict[str, float]"
  "text: str -> keywords: set[str]"

  # 3. 可選類型
  "context: str, hint: Optional[str] -> answer: str"

  # 4. 聯合類型
  "input: str -> output: Union[str, int]"

  # 5. 自定義類型
  class SearchResult(BaseModel):
      title: str
      content: str
      score: float

  "query: str -> results: list[SearchResult]"

  複雜類型範例

  from pydantic import BaseModel
  from typing import List, Dict, Optional

  class ArticleMetadata(BaseModel):
      title: str
      author: str
      publish_date: str
      tags: List[str]

  class ContentAnalysis(dspy.Signature):
      """分析文章內容並提取元數據"""

      raw_text: str = dspy.InputField(desc="原始文章文本")
      metadata: ArticleMetadata =
  dspy.OutputField(desc="提取的文章元數據")
      key_points: List[str] = dspy.OutputField(desc="文章要點列表")
      sentiment_scores: Dict[str, float] =
  dspy.OutputField(desc="各維度情感分數")

  # 使用
  analyzer = dspy.ChainOfThought(ContentAnalysis)
  article = "標題：AI的未來發展\n作者：張三\n發布日期：2024-01-15\n內容：     
  人工智能技術正在快速發展..."

  result = analyzer(raw_text=article)
  print(f"元數據: {result.metadata}")
  print(f"關鍵點: {result.key_points}")
  print(f"情感分數: {result.sentiment_scores}")

  1.7 設計最佳實踐

  1. 語義清晰性

  # 好的範例
  "user_query, search_results -> relevant_answer"

  # 不好的範例
  "input1, input2 -> output"

  2. 類型明確性

  # 明確類型有助於LM理解
  "question: str, options: list[str] -> choice_index: int, confidence:        
  float"

  3. 漸進式設計

  # 從簡單開始
  "text -> summary"

  # 需要時再添加複雜性
  class AdvancedSummarization(dspy.Signature):
      """高級文檔摘要，包含結構化輸出"""
      text: str = dspy.InputField()
      summary: str = dspy.OutputField(desc="主要內容摘要")
      key_entities: list[str] = dspy.OutputField(desc="重要實體列表")
      sentiment: Literal['positive', 'negative', 'neutral'] =
  dspy.OutputField()

  4. 避免過早優化

  讓DSPy優化器來調整細節，專注於語義清晰度：

  # 專注語義，讓優化器處理細節
  "financial_report -> investment_recommendation"

  # 而不是過度指定
  "quarterly_financial_statement_with_revenue_and_expenses ->
  detailed_investment_advice_with_risk_assessment"

  ---