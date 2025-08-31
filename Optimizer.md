
● DSPy 解講：第三部分 - Optimizers（優化器）：性能提升

  3.1 DSPy優化器核心概念

  什麼是DSPy Optimizer？

  DSPy優化器是自動調優DSPy程序參數的演算法，能夠：

  - 自動優化提示：生成更有效的指令和示例
  - 調整LM權重：透過微調提升模型性能
  - 最大化指標：針對特定評估標準進行優化
  - 減少人工調整：避免手動試錯的繁瑣過程

  優化器的三要素

  每個DSPy優化器都需要三個核心輸入：

  optimizer = dspy.SomeOptimizer(
      metric=YOUR_METRIC,        # 1. 評估指標
      **optimizer_config         # 優化器特定配置
  )

  optimized_program = optimizer.compile(
      YOUR_PROGRAM,              # 2. DSPy程序
      trainset=YOUR_TRAINSET     # 3. 訓練數據
  )

  優化器的工作原理

  graph TD
      A[原始程序] --> B[收集執行軌跡]
      B --> C[分析成功模式]
      C --> D[生成候選改進]
      D --> E[評估候選方案]
      E --> F[選擇最佳配置]
      F --> G[優化後程序]

      H[訓練數據] --> B
      I[評估指標] --> E

  3.2 優化器分類與詳解

  🎯 自動Few-Shot學習優化器

  這類優化器專注於自動生成和選擇最佳示例：

  1. LabeledFewShot - 標記示例選擇器

  功能：從已標記的數據中隨機選擇k個示例作為few-shot demos

  from dspy.teleprompt import LabeledFewShot

  # 創建帶標記的訓練集
  trainset = [
      dspy.Example(question="什麼是機器學習？",
  answer="機器學習是AI的一個分支..."),
      dspy.Example(question="深度學習和機器學習的區別？",
  answer="深度學習是機器學習的子集..."),
      # ... 更多標記示例
  ]

  # 配置優化器
  optimizer = LabeledFewShot(k=3)  # 選擇3個示例
  optimized_program = optimizer.compile(program, trainset=trainset)

  適用場景：
  - 有充足標記數據
  - 快速原型驗證
  - 基準線建立

  2. BootstrapFewShot - 自舉示例生成器

  功能：使用教師模型生成高質量的完整示例

  from dspy.teleprompt import BootstrapFewShot

  def accuracy_metric(example, pred, trace=None):
      """自定義評估指標"""
      return example.answer.lower() in pred.answer.lower()

  optimizer = BootstrapFewShot(
      metric=accuracy_metric,
      max_bootstrapped_demos=4,  # 生成4個自舉示例
      max_labeled_demos=2        # 加上2個標記示例
  )

  optimized_program = optimizer.compile(program, trainset=trainset)

  工作流程：
  1. 用原始程序處理訓練數據
  2. 用評估指標篩選高質量軌跡
  3. 將成功軌跡轉換為few-shot示例
  4. 組合標記示例和生成示例

  3. BootstrapFewShotWithRandomSearch - 隨機搜索增強

  功能：結合自舉生成和隨機搜索，找到最佳示例組合

  optimizer = BootstrapFewShotWithRandomSearch(
      metric=accuracy_metric,
      max_bootstrapped_demos=4,
      max_labeled_demos=2,
      num_candidate_programs=10,  # 評估10個候選程序
      num_threads=4              # 並行處理
  )

  適用場景：
  - 中等規模數據（50+示例）
  - 需要更好性能
  - 有計算資源進行搜索

  4. KNNFewShot - 相似性驅動示例選擇

  功能：為每個輸入找到最相似的k個示例

  optimizer = KNNFewShot(
      k=3,                    # 每次選擇3個最相似示例
      metric=accuracy_metric,
      embedding_model="text-embedding-ada-002"
  )

  🧠 自動指令優化器

  這類優化器專注於生成和優化自然語言指令：

  5. COPRO - 協調優化器

  功能：通過坐標上升法迭代改進每個模組的指令

  from dspy.teleprompt import COPRO

  optimizer = COPRO(
      metric=accuracy_metric,
      depth=3,        # 進行3輪指令改進迭代
      breadth=10      # 每輪生成10個候選指令
  )

  optimized_program = optimizer.compile(program, trainset=trainset)

  工作原理：
  1. 為每個模組生成多個候選指令
  2. 逐個測試每個候選指令的效果
  3. 選擇最佳指令進入下一輪
  4. 重複直到收斂或達到最大迭代次數

  6. MIPROv2 - 多指令提示優化器 v2

  功能：同時優化指令和示例，使用貝葉斯優化

  from dspy.teleprompt import MIPROv2

  optimizer = MIPROv2(
      metric=accuracy_metric,
      auto="light",           # 自動配置模式：light/medium/heavy
      num_threads=8,          # 並行線程數
      max_bootstrapped_demos=3,
      max_labeled_demos=2
  )

  optimized_program = optimizer.compile(program, trainset=trainset)

  三階段優化：
  1. 引導階段：收集高質量執行軌跡
  2. 建議階段：基於數據和軌跡生成候選指令
  3. 搜索階段：使用貝葉斯優化找到最佳組合

  自動配置模式：
  - light：快速優化，適合原型開發
  - medium：平衡質量和速度
  - heavy：最高質量，需要更多計算資源

  7. GEPA - 基於反思的優化器

  功能：讓LM反思程序軌跡，識別問題並提出改進

  from dspy.teleprompt import GEPA

  optimizer = GEPA(
      metric=accuracy_metric,
      reflection_steps=3,     # 進行3步反思
      domain_feedback="這是一個科學問答系統，需要準確性和專業性"
  )

  反思過程：
  1. 分析程序執行軌跡
  2. 識別成功和失敗的模式
  3. 基于領域知識提出改進建議
  4. 生成針對性的新指令

  ⚙️ 自動微調優化器

  8. BootstrapFinetune - 自舉微調優化器

  功能：將基于提示的程序蒸餾為微調權重

  from dspy.teleprompt import BootstrapFinetune

  optimizer = BootstrapFinetune(
      metric=accuracy_metric,
      num_threads=4,
      target_model="meta-llama/Llama-2-7b-hf"  # 要微調的目標模型
  )

  finetuned_program = optimizer.compile(program, trainset=trainset)

  微調流程：
  1. 使用大模型生成高質量訓練數據
  2. 篩選成功的輸入-輸出對
  3. 構建微調數據集
  4. 對小模型進行微調
  5. 用微調模型替換原始LM調用

  優勢：
  - 顯著降低推理成本
  - 提升響應速度
  - 保持或提升性能

  🔄 程序轉換優化器

  9. Ensemble - 集成優化器

  功能：組合多個程序版本，提升整體性能

  from dspy.teleprompt import Ensemble

  # 先創建多個不同的優化版本
  programs = []
  for i in range(5):
      opt = BootstrapFewShot(metric=accuracy_metric)
      prog = opt.compile(base_program, trainset=trainset)
      programs.append(prog)

  # 創建集成
  ensemble_optimizer = Ensemble(reduce_fn=dspy.majority)
  ensemble_program = ensemble_optimizer.compile(programs)

  3.3 優化器選擇指南

  基於數據量的選擇

  def choose_optimizer_by_data_size(trainset_size, budget="medium"):
      """根據數據規模和預算選擇優化器"""

      if trainset_size <= 10:
          return dspy.BootstrapFewShot(max_bootstrapped_demos=4)

      elif trainset_size <= 50:
          return dspy.BootstrapFewShotWithRandomSearch(
              max_bootstrapped_demos=4,
              num_candidate_programs=5
          )

      elif trainset_size <= 200:
          if budget == "light":
              return dspy.MIPROv2(auto="light")
          else:
              return dspy.MIPROv2(auto="medium")

      else:  # > 200 examples
          if budget == "heavy":
              return dspy.MIPROv2(auto="heavy")
          else:
              return dspy.BootstrapFinetune()

  基於任務類型的選擇

  | 任務類型 | 推薦優化器                             | 理由           |      
  |------|-----------------------------------|--------------|
  | 分類任務 | LabeledFewShot → BootstrapFewShot |
  標記數據充足，示例效果好 |
  | 生成任務 | MIPROv2                           |
  指令優化對生成質量影響大 |
  | 推理任務 | COPRO → MIPROv2                   | 需要精確的推理指令    |    
  | 工具使用 | GEPA                              | 需要基于反思的策略調整     
   |
  | 生產部署 | BootstrapFinetune                 | 成本和延遲優化      |      

  3.4 實際優化範例

  範例1：文本分類優化

  import dspy
  from dspy.datasets import DataLoader

  # 1. 準備數據和指標
  def classification_accuracy(example, pred, trace=None):
      return example.label == pred.label

  # 載入數據
  trainset = [
      dspy.Example(text="這部電影很棒", label="正面"),
      dspy.Example(text="服務太差了", label="負面"),
      # ... 更多數據
  ]

  # 2. 定義基礎程序
  classifier = dspy.ChainOfThought('text -> label')

  # 3. 選擇並配置優化器
  optimizer = dspy.MIPROv2(
      metric=classification_accuracy,
      auto="medium",
      num_threads=4
  )

  # 4. 執行優化
  optimized_classifier = optimizer.compile(classifier, trainset=trainset)     

  # 5. 測試效果
  test_result = optimized_classifier(text="產品質量不錯")
  print(f"分類結果: {test_result.label}")
  print(f"推理過程: {test_result.reasoning}")

  範例2：RAG系統優化

  class RAGSystem(dspy.Module):
      def __init__(self, num_docs=5):
          super().__init__()
          self.num_docs = num_docs
          self.respond = dspy.ChainOfThought('context, question ->
  response')

      def forward(self, question):
          context = self.search(question, k=self.num_docs)
          return self.respond(context=context, question=question)

      def search(self, query, k):
          # 模擬檢索功能
          return [f"相關文檔{i}: 關於{query}的信息..." for i in range(k)]     

  # 定義評估指標
  def rag_f1_score(example, pred, trace=None):
      # 簡化的F1計算
      pred_words = set(pred.response.lower().split())
      true_words = set(example.answer.lower().split())
      if not pred_words or not true_words:
          return 0.0

      intersection = len(pred_words & true_words)
      precision = intersection / len(pred_words)
      recall = intersection / len(true_words)

      return 2 * precision * recall / (precision + recall) if (precision +    
   recall) > 0 else 0.0

  # 準備RAG訓練數據
  rag_trainset = [
      dspy.Example(
          question="什麼是人工智能？",
          answer="人工智能是模擬人類智能的計算機系統"
      ),
      # ... 更多QA對
  ]

  # 優化RAG系統
  rag_system = RAGSystem()
  rag_optimizer = dspy.MIPROv2(
      metric=rag_f1_score,
      auto="light"
  )

  optimized_rag = rag_optimizer.compile(rag_system, trainset=rag_trainset)    

  3.5 高級優化策略

  多階段優化

  def multi_stage_optimization(program, trainset, devset):
      """多階段漸進式優化策略"""

      # 階段1：快速示例優化
      stage1_opt = dspy.BootstrapFewShot(
          metric=accuracy_metric,
          max_bootstrapped_demos=2
      )
      stage1_prog = stage1_opt.compile(program, trainset=trainset)

      # 階段2：指令優化
      stage2_opt = dspy.MIPROv2(
          metric=accuracy_metric,
          auto="light"
      )
      stage2_prog = stage2_opt.compile(stage1_prog, trainset=trainset)        

      # 階段3：集成優化
      programs = [stage2_prog]
      for _ in range(3):
          variant_opt = dspy.MIPROv2(metric=accuracy_metric, auto="light")    
          variant = variant_opt.compile(stage1_prog, trainset=trainset)       
          programs.append(variant)

      ensemble_opt = dspy.Ensemble()
      final_prog = ensemble_opt.compile(programs)

      return final_prog

  優化器組合模式

  class BetterTogetherOptimization:
      """組合多個優化器獲得更好效果"""

      def __init__(self, base_metric):
          self.metric = base_metric

      def optimize_pipeline(self, program, trainset, budget="medium"):        
          """優化管道：示例 → 指令 → 微調"""

          # 步驟1：生成高質量示例
          bootstrap_opt = dspy.BootstrapFewShot(
              metric=self.metric,
              max_bootstrapped_demos=5
          )
          step1_prog = bootstrap_opt.compile(program, trainset=trainset)      

          # 步驟2：優化指令
          if budget in ["medium", "heavy"]:
              instruction_opt = dspy.MIPROv2(
                  metric=self.metric,
                  auto="medium" if budget == "medium" else "heavy"
              )
              step2_prog = instruction_opt.compile(step1_prog,
  trainset=trainset)
          else:
              step2_prog = step1_prog

          # 步驟3：微調（如果預算允許）
          if budget == "heavy":
              finetune_opt = dspy.BootstrapFinetune(metric=self.metric)       
              final_prog = finetune_opt.compile(step2_prog,
  trainset=trainset)
          else:
              final_prog = step2_prog

          return final_prog

  3.6 優化效果評估

  性能對比框架

  def compare_optimizers(base_program, trainset, devset, optimizers):
      """比較不同優化器的效果"""

      results = {}

      # 測試基準程序
      baseline_scores = [accuracy_metric(ex, base_program(**ex.inputs()))     
                        for ex in devset]
      results['baseline'] = sum(baseline_scores) / len(baseline_scores)       

      # 測試各個優化器
      for name, optimizer in optimizers.items():
          print(f"測試優化器: {name}")
          optimized = optimizer.compile(base_program, trainset=trainset)      

          opt_scores = [accuracy_metric(ex, optimized(**ex.inputs()))
                       for ex in devset]
          results[name] = sum(opt_scores) / len(opt_scores)

      # 輸出比較結果
      print("\n優化器效果比較:")
      print("-" * 40)
      for name, score in results.items():
          improvement = (score - results['baseline']) * 100
          print(f"{name:20}: {score:.3f} (+{improvement:+.1f}%)")

      return results

  # 使用範例
  optimizers_to_test = {
      'LabeledFewShot': dspy.LabeledFewShot(k=3),
      'BootstrapFewShot': dspy.BootstrapFewShot(metric=accuracy_metric),      
      'MIPROv2_light': dspy.MIPROv2(metric=accuracy_metric, auto="light"),    
  }

  comparison_results = compare_optimizers(
      base_program=classifier,
      trainset=trainset,
      devset=devset,
      optimizers=optimizers_to_test
  )

  3.7 優化器最佳實踐

  1. 評估指標設計

  def design_comprehensive_metric(task_type):
      """根據任務類型設計綜合評估指標"""

      if task_type == "qa":
          def qa_metric(example, pred, trace=None):
              # 結合準確性、完整性和相關性
              accuracy = float(example.answer.lower() in
  pred.answer.lower())
              relevance = len(set(pred.answer.split()) &
  set(example.answer.split())) / len(set(example.answer.split()))
              return (accuracy + relevance) / 2
          return qa_metric

      elif task_type == "classification":
          def classification_metric(example, pred, trace=None):
              return float(example.label == pred.label)
          return classification_metric

      # 可擴展到其他任務類型...

  2. 數據分割策略

  def smart_data_split(dataset, train_ratio=0.7, val_ratio=0.15):
      """智能數據分割，確保類別平衡"""
      import random
      from collections import defaultdict

      # 按標籤分組
      label_groups = defaultdict(list)
      for example in dataset:
          label = example.label if hasattr(example, 'label') else
  'default'
          label_groups[label].append(example)

      trainset, valset, testset = [], [], []

      # 對每個類別進行分割
      for label, examples in label_groups.items():
          random.shuffle(examples)
          n = len(examples)
          train_end = int(n * train_ratio)
          val_end = int(n * (train_ratio + val_ratio))

          trainset.extend(examples[:train_end])
          valset.extend(examples[train_end:val_end])
          testset.extend(examples[val_end:])

      return trainset, valset, testset

  3. 優化過程監控

  class OptimizationTracker:
      """優化過程追蹤和監控"""

      def __init__(self):
          self.history = []

      def track_iteration(self, iteration, score, program_config):
          """記錄每次迭代的結果"""
          self.history.append({
              'iteration': iteration,
              'score': score,
              'config': program_config,
              'timestamp': datetime.now()
          })

      def get_best_config(self):
          """獲取最佳配置"""
          if not self.history:
              return None
          return max(self.history, key=lambda x: x['score'])

      def plot_progress(self):
          """繪製優化進展圖"""
          scores = [h['score'] for h in self.history]
          iterations = [h['iteration'] for h in self.history]

          import matplotlib.pyplot as plt
          plt.figure(figsize=(10, 6))
          plt.plot(iterations, scores, marker='o')
          plt.title('Optimization Progress')
          plt.xlabel('Iteration')
          plt.ylabel('Score')
          plt.grid(True)
          plt.show()

  ---