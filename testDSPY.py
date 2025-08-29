import dspy

HOST = "http://192.168.0.156:8000"   # 換成你的位址
MODEL = "openai//tmp/k8s/model/Qwen3-4B"        # 注意 openai/ 前綴 + 你的 model_id

lm = dspy.LM(
    model=MODEL,
    api_base=HOST + "/v1",
    api_key="sk-local",           # vLLM 預設不驗證，給個字串即可
    max_tokens=1024,
    temperature=0.2,
    timeout=120
)

dspy.configure(lm=lm)

# 快速測試
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

#response = lm("用三點條列 vLLM 的優勢")
#print(response)

# Define a module (ChainOfThought) and assign it a signature (return an answer, given a question).
qa = dspy.ChainOfThought('question -> answer')

# Run with the default LM configured with `dspy.configure` above.
response = qa(question="How many floors are in the castle David Gregory inherited?")
print(response.answer+'\n')
print(response.reasoning)

# 正確的 DSPy 模組使用方式

# Summarize 範例 - 使用正確的語法
summarizer = dspy.ChainOfThought('text -> summary')
result = summarizer(text="DSPy 是一個模組化 LLM pipeline 框架，支持 RAG、CoT、ReAct...")
print("摘要:", result.summary)

# 分類範例  
classifier = dspy.Predict('sentence -> sentiment: str')
sentiment_result = classifier(sentence="這個框架真的很棒!")
print("情感:", sentiment_result.sentiment)
sentiment_result = classifier(sentence="fuck you!")
print("情感:", sentiment_result.sentiment)
sentiment_result = classifier(sentence="我想拋下一切")
print("情感:", sentiment_result.sentiment)
# 問答範例
qa_simple = dspy.Predict('question -> answer')
qa_result = qa_simple(question="DSPy 的主要優勢是什麼?")
print("回答:", qa_result.answer)
