import os
import pickle
import pandas as pd

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

documents_dir = "/app/documents"
all_docs = []

print(f"'{documents_dir}' フォルダからドキュメントを読み込んでいます...")

for filename in os.listdir(documents_dir):
    filepath = os.path.join(documents_dir, filename)
    
    # 1. PDFの読み込み
    if filename.endswith(".pdf"):
        loader = PyPDFLoader(filepath)
        all_docs.extend(loader.load())
        print(f"  - 読み込み完了 [PDF]: {filename}")

    # 2. Excelの読み込み (.xlsx, .xls)
    elif filename.endswith((".xlsx", ".xls")):
        try:
            excel_file = pd.ExcelFile(filepath)
            for sheet_name in excel_file.sheet_names:
                df = pd.read_excel(filepath, sheet_name=sheet_name)
                
                if df.empty:
                    continue
                
                df = df.fillna("")
                
                # --- 追加: メタデータ（1〜3行目）と本文テーブルを切り分ける ---
                # タイトルや場所、出席者などのヘッダー情報をテキストとして抽出
                header_text = f"【ドキュメント情報】\nファイル名: {filename}\n"
                
                # 上位行から「日時」「場所」「出席者」などのテキストを拾って固定ヘッダー化
                for row in df.iloc[:3].itertuples(index=False):
                    row_str = " ".join([str(val) for val in row if str(val).strip() != ""])
                    if row_str:
                        header_text += f"{row_str}\n"
                
                header_text += "\n【詳細内容】\n"
                table_text = df.iloc[3:].to_markdown(index=False) # 4行目以降をテーブル化
                
                # ヘッダー情報 ＋ 本文テーブル を結合
                full_content = header_text + table_text
                
                doc = Document(
                    page_content=full_content,
                    metadata={"source": filepath, "sheet": sheet_name}
                )
                all_docs.append(doc)
            print(f"  - 読み込み完了 [Excel]: {filename}")
        except Exception as e:
            print(f"  - エラー [Excel]: {filename} の読み込みに失敗しました ({e})")

if not all_docs:
    print("対象のドキュメントが見つかりませんでした。")
else:
    print("\nドキュメントを条件分岐で分割しています...")
    
    # ドキュメントを条件分岐で分割＆共通ヘッダーの埋め込み
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=150)
    splits = []
    
    for doc in all_docs:
        # メタヘッダー情報（ドキュメント情報）と本文を分離して保持
        content_parts = doc.page_content.split("\n\n【詳細内容】\n")
        meta_header = content_parts[0] if len(content_parts) > 1 else ""
        body_text = content_parts[1] if len(content_parts) > 1 else doc.page_content

        # 本文側をチャンク分割
        sub_splits = text_splitter.split_documents([Document(page_content=body_text, metadata=doc.metadata)])
        
        # 分割された全チャンクの先頭に共通メタヘッダーを物理的に結合する
        for sub_doc in sub_splits:
            contextualized_content = f"{meta_header}\n\n【詳細内容】\n{sub_doc.page_content}"
            splits.append(Document(page_content=contextualized_content, metadata=sub_doc.metadata))

    # ChromaDBへの保存
    print("ベクトル化を行い、ChromaDBに保存しています...")
    embeddings = OllamaEmbeddings(
        model="bge-m3",
        base_url=OLLAMA_HOST
    )
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )

    # BM25インデックスの保存
    print("BM25インデックスを作成・保存しています...")
    bm25_retriever = BM25Retriever.from_documents(splits)
    with open("./bm25_retriever.pkl", "wb") as f:
        pickle.dump(bm25_retriever, f)

    print("\nすべてのインデックス作成が完了しました！")