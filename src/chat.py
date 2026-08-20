import os
import pickle
import logging

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.prompts import PromptTemplate
from langchain_community.document_compressors.flashrank_rerank import FlashrankRerank

# --- ログ設定 ---
logging.basicConfig(
    filename="rag_debug.log",
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    encoding="utf-8"
)

# --- 質問テキストの安全化処理 ---
def sanitize_text(text: str) -> str:
    """不正なサロゲートペア文字などを除去・置き換えする"""
    if not text:
        return ""
    # utf-8 に一度エンコードし、エラー文字（サロゲート等）を無視してデコード
    return text.encode('utf-8', 'ignore').decode('utf-8', 'ignore')

def extract_body_preview(page_content: str, max_chars: int = 200) -> str:
    """共通ヘッダーを除去し、詳細内容の本文から抜粋を生成する"""
    if "【詳細内容】" in page_content:
        body = page_content.split("【詳細内容】", 1)[1].strip()
    else:
        body = page_content.strip()
    clean_body = body.replace("\n", " ").replace("\r", " ")
    # 連続スペースを1つに圧縮
    clean_body = " ".join(clean_body.split())
    if len(clean_body) > max_chars:
        return clean_body[:max_chars] + "..."
    return clean_body

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

# 1. ロード処理
print("ベクトルDB（ChromaDB）およびインデックスをロード中...")
embeddings = OllamaEmbeddings(
    model="bge-m3",
    base_url=OLLAMA_HOST
)
vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

# 類似度検索ではなく MMR を使用して多様なチャンクを取得
vector_retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 10,           # 最終取得数
        "fetch_k": 20,     # 候補として取得する件数
        "lambda_mult": 0.5 # 0.0に近づくほど多様性重視、1.0に近づくほど類似度重視
    }
)

with open("./bm25_retriever.pkl", "rb") as f:
    bm25_retriever = pickle.load(f)
bm25_retriever.k = 10

# 2. 設定
ensemble_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, vector_retriever],
    weights=[0.5, 0.5]
)
# リランカーの抽出件数を 3 -> 5 に拡張
compressor = FlashrankRerank(top_n=5)

llm = OllamaLLM(
    model="qwen2.5:3b",
    base_url=OLLAMA_HOST
)

prompt_template = """
与えられた文脈情報のみに基づいて、質問に答えてください。
特にタスクやアクションアイテムを問われた場合は、テキスト内に明確に記載されている具体的内容（担当者、期限、提出先等）を優先して抽出してください。
もし文脈情報に答えがない場合は、「文脈情報に答えはありません。」と答えてください。

# 文脈情報
{context}

# 質問
{question}

# 回答
"""
PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

print("\n==================================================")
print("【ハイブリッド検索 + リランク搭載 RAG】テスト環境")
print("※デバッグログは 'rag_debug.log' に出力されます")
print("質問を入力してください（'exit' で終了）")
print("==================================================\n")

while True:
    question = input("質問 > ")
    if question.lower() == 'exit':
        break
    if not question.strip():
        continue

    question = sanitize_text(question)

    # --- 1: ハイブリッド検索（BM25 + Vector） ---
    hybrid_docs = ensemble_retriever.invoke(question)
    
    # 【追加】リランク前の結果をログ出力
    logging.info(f"=== QUESTION: {question} ===")
    logging.info(f"[STAGE 1: Hybrid Retrieval] Total retrieved: {len(hybrid_docs)} chunks")
    for i, doc in enumerate(hybrid_docs):
        sheet = doc.metadata.get("sheet", "")
        sheet_info = f" (Sheet: {sheet})" if sheet else ""
        preview = extract_body_preview(doc.page_content, max_chars=200)
        logging.info(f"  Hybrid Rank [{i+1:02d}]{sheet_info}: {preview}")

    # --- 2: リランク（FlashRank） ---
    reranked_docs = compressor.compress_documents(documents=hybrid_docs, query=question)

    # 重複するコンテキストを間引いて、トークン消費を抑えつつ異なるチャンクを入れる
    unique_docs = []
    seen_contents = set()
    for doc in reranked_docs:
        if doc.page_content not in seen_contents:
            unique_docs.append(doc)
            seen_contents.add(doc.page_content)
    
    reranked_docs = unique_docs

    # 【追加】リランク後の結果をログ出力
    logging.info(f"[STAGE 2: Reranked (Top {len(reranked_docs)})]")
    for i, doc in enumerate(reranked_docs):
        score = doc.metadata.get("relevance_score", doc.metadata.get("score", None))
        score_str = f" [Score: {score:.4f}]" if isinstance(score, (int, float)) else ""
        sheet = doc.metadata.get("sheet", "")
        sheet_info = f" (Sheet: {sheet})" if sheet else ""
        preview = extract_body_preview(doc.page_content, max_chars=200)
        logging.info(f"  Final Rank  [{i+1:02d}]{score_str}{sheet_info}: {preview}")
    logging.info("=" * 70)

    # --- 3: LLM回答生成 ---
    context_text = "\n\n".join([doc.page_content for doc in reranked_docs])
    full_prompt = PROMPT.format(context=context_text, question=question)
    
    response = llm.invoke(full_prompt)
    print("\n回答:\n", response, "\n")