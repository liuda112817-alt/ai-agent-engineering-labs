import os
import sys
import chromadb
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_deepseek import ChatDeepSeek
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer, CrossEncoder

load_dotenv()

# ==================== 全局配置 ====================
BASE_DIR = Path(__file__).parent
DOCS_DIR = BASE_DIR / "docs"
CHROMA_DIR = BASE_DIR / "chroma_data"

# ==================== Chroma 客户端与集合 ====================
client = chromadb.PersistentClient(path=str(CHROMA_DIR))
collection = client.get_or_create_collection(
    name="it_policies_bge_small_zh_v1_5",
    embedding_function=None, 
    configuration={"hnsw": {"space": "cosine"}}
)

QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："

_embedding_model = None
def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        # ==================== 加载模型 ====================
        print("正在加载 BGE 模型...")
        _embedding_model = SentenceTransformer("BAAI/bge-small-zh-v1.5", device="cpu")
    
    return _embedding_model

_reranker = None
def get_reranker():
    global _reranker
    if _reranker is None:
        print("正在加载 BGE 重排模型...")
        _reranker = CrossEncoder("BAAI/bge-reranker-base", device="cpu")
    
    return _reranker

_llm = None
def get_llm():
    global _llm
    if _llm is None:
        _llm = ChatDeepSeek(model="deepseek-chat", timeout=30, max_retries=0)
    
    return _llm

# ==================== 模式一：ingest ====================
def ingest():    
    embedding_model = get_embedding_model()
    print(f"\n========== ingest: 读取 {DOCS_DIR} 下的文件 ==========")

    documents = []
    for path in sorted(DOCS_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        documents.append(Document(
            page_content=text,
            metadata={"source": path.stem}
        ))
        print(f"  读取: {path.name} ({len(text)} 字符)")
    
    if not documents:
        print(f"  {DOCS_DIR} 下没有找到 .txt 文件")
        return
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=40, # 每个切块的最大长度上限
        chunk_overlap=0, # 相邻切块之间的重叠长度
        length_function=len, # 如何计算"长度"
        add_start_index=True, # 是否在 metadata 中记录起始位置
    )
    chunks = splitter.split_documents(documents)

    ids = []
    texts = []
    metadatas = []

    for i, chunk in enumerate(chunks):
        chunk_id = f"chunk-{i}"
        ids.append(chunk_id)
        texts.append(chunk.page_content)
        metadatas.append({
            "source": chunk.metadata["source"],
            "start_index": chunk.metadata["start_index"],
        })
    
    # 编码
    print(f"正在编码 {len(texts)} 个切块...")
    vectors = embedding_model.encode(texts, normalize_embeddings=True)

    # 写入Chroma
    # 先清空以免重复
    existing = collection.get(include=[])
    if existing["ids"]:
        collection.delete(ids=existing["ids"])
    
    collection.add(
        ids=ids,
        embeddings=vectors.tolist(),
        documents=texts,
        metadatas=metadatas,
    )

    print(f" 写入完成，当前记录数: {collection.count()}")
    print("\n切块详情:")
    for i, (cid, text, meta) in enumerate(zip(ids, texts, metadatas)):
        print(f"  [{cid}] source={meta['source']} | start_index={meta['start_index']}")
        print(f"    正文: {text}")

def inspect():
    count = collection.count()
    print(f"集合记录数: {count}")
    if count == 0:
        print("  集合为空，请先运行 ingest。")
        return
    
    target_id = "chunk-0"
    record = collection.get(
        ids=[target_id],
        include=["documents", "metadatas", "embeddings"],
    )
    
    if not record["ids"]:
        print(f"未找到 {target_id}")
        return
    
    print(f"\n--- 记录 {target_id} ---")
    print(f"正文: {record['documents'][0]}")
    print(f"来源: {record['metadatas'][0]['source']}")
    print(f"起始位置: {record['metadatas'][0]['start_index']}")
    emb = record["embeddings"][0]
    print(f"向量维度: {len(emb)}")

def retrieve(question, top_k=3) -> list[dict]:
    embedding_model = get_embedding_model()
    query_vec = embedding_model.encode([QUERY_PREFIX + question], normalize_embeddings=True)

    result = collection.query(
        query_embeddings=query_vec.tolist(),
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    ids = result["ids"][0]
    dists = result["distances"][0]
    docs = result["documents"][0]
    metas = result["metadatas"][0]
    
    candidates = []
    for cid, dist, doc, meta in zip(ids, dists, docs, metas):
        candidates.append({
            "chunk_id": cid,
            "text": doc,
            "source": meta.get("source"),
            "start_index": meta.get("start_index"),
            "score": 1.0 - float(dist),
        })
    return candidates

def query(question):
    print(f"\n========== query: {question} ==========")
    print(f"集合记录数: {collection.count()}")
    candidates = retrieve(question, top_k=3)
    for rank, c in enumerate(candidates, start=1):
        print(f"\n排名 {rank}")
        print(f"  切块 ID:  {c['chunk_id']}")
        print(f"  分数:     {c['score']:.4f}")
        print(f"  来源:     {c['source']}")
        print(f"  位置:     {c['start_index']}")
        print(f"  正文:     {c['text']}")

def answer(question: str, recall_k: int = 3, context_k: int = 1) -> str:
    print(f"\n========== answer: {question} ==========")
    print(f"集合记录数: {collection.count()}")

    # 召回
    candidates = retrieve(question, top_k=recall_k)
    print(f"\n召回 ID: {[c['chunk_id'] for c in candidates]}")
    for c in candidates:
        print(f"  [{c['chunk_id']}] 向量分数: {c['score']:.4f} | 来源: {c['source']} | {c['text']}")
    
    if not candidates:
        msg = "根据现有资料无法回答该问题（未检索到任何候选）。"
        print(f"\n {msg}")
        return msg
    
    # 重排
    reranker = get_reranker()
    pairs = [(question, c["text"]) for c in candidates]
    rerank_scores = reranker.predict(pairs)
    for c, s in zip(candidates, rerank_scores):
        c["rerank_score"] = float(s)
    reranked = sorted(candidates, key=lambda x: -x["rerank_score"])

    print(f"\n重排后顺序:")
    for c in reranked:
        print(f"  [{c['chunk_id']}] 重排分数: {c['rerank_score']:.4f}")
    
    selected = reranked[:context_k]
    print(f"\n重排选中 ID: {[c['chunk_id'] for c in selected]}")

    context_parts = []
    for i, c in enumerate(selected, start=1):
        context_parts.append(f"[{i}] 来源：{c['source']} | 位置：{c['start_index']} | 正文：{c['text']}")
    context_text = "\n".join(context_parts)

    print(f"\n实际传给模型的资料上下文:")
    print(context_text)

    prompt = f"""你是一个严谨的 IT 设备管理助手。请严格依据下面提供的资料回答用户问题。

要求：
1. 只使用【参考资料】中的信息作答，不要编造，不要依赖你自己的常识。
2. 每个事实结论后面必须用 [编号] 标注依据，例如 [1]。
3. 必须保留原文中的适用条件（例如"显示器"、"耳机"、"办公区域"、"定制商品"等）。不得把特定条件下的规则泛化为"所有设备"或"所有情形"。
4. 如果资料不足以完整回答用户问题，请明确说明"根据现有资料无法回答该问题"，并指出缺少哪方面的信息。不要根据常识猜测。

【参考资料】
{context_text}

【用户问题】
{question}
"""
    llm = get_llm()
    print(f"\n正在调用 DeepSeek 生成回答...")
    response = llm.invoke(prompt)
    answer_text = response.content
    
    print(f"\n最终回答:\n{answer_text}")
    return answer_text

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python main.py [ingest|inspect]")
        sys.exit(1)
    
    cmd = sys.argv[1].lower()
    if cmd == "ingest":
        ingest()
    elif cmd == "inspect":
        inspect()
    elif cmd == "query":
        if len(sys.argv) < 3:
            print('用法: python main.py query "你的问题"')
            sys.exit(1)
        query(sys.argv[2])
    elif cmd == "ask":
        if len(sys.argv) < 3:
            print('用法: python main.py ask "你的问题"')
            sys.exit(1)
        answer(sys.argv[2])
    else:
        print(f"未知命令: {cmd}")
        sys.exit(1)
