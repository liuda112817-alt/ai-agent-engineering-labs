import jieba
import chromadb
import numpy as np
from pathlib import Path
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from langchain_deepseek import ChatDeepSeek
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

llm = ChatDeepSeek(
    model="deepseek-chat", 
    timeout=30, 
    max_retries=0,
)

client = chromadb.PersistentClient(
    path=str(BASE_DIR / "chroma_lab_data")
)

collection = client.get_or_create_collection(
    name="policies_bge_small_zh_v1_5",
    embedding_function=None, 
    configuration={"hnsw": {"space": "cosine"}},
)

print("正在加载本地中文模型 BAAI/bge-small-zh-v1.5...")
embedding_model = SentenceTransformer(
    "BAAI/bge-small-zh-v1.5",
    device="cpu",
)

print("正在加载重排模型 BAAI/bge-reranker-base...")
reranker = CrossEncoder(
    "BAAI/bge-reranker-base",
    device="cpu"
)

# corpus = [
#     "Hello there good man!",
#     "It is quite windy in London",
#     "How is the weather today?"
# ]

doc_1 = Document(
    page_content="普通商品签收后7天内可申请退货，商品需保持未使用且包装完整。\n\n定制商品不支持无理由退货，存在质量问题时可联系售后处理。",
    metadata={"source": "退货政策"}
)

doc_2 = Document(
    page_content="现货商品付款后48小时内发货，预售商品以商品页约定时间为准。\n\n偏远地区配送预计需要5至7天，具体时效以物流信息为准。",
    metadata={"source": "物流政策"}
)

doc_3 = Document(
    page_content="电子发票将在订单完成后发送至预留邮箱。",
    metadata={"source": "发票政策"}
)

raw_documents = [doc_1, doc_2, doc_3]

splitter = RecursiveCharacterTextSplitter(
    chunk_size=40, # 每个切块的最大长度上限
    chunk_overlap=0, # 相邻切块之间的重叠长度
    length_function=len, # 如何计算"长度"
    add_start_index=True, # 是否在 metadata 中记录起始位置
)

# print(f"\n--- doc_1的metadata: {doc_1.metadata['source']} ---")
# print(f"\n--- doc_1的page_content: {doc_1.page_content} ---")
# print(f"\n--- doc_2的metadata: {doc_2.metadata['source']} ---")
# print(f"\n--- doc_2的page_content: {doc_2.page_content} ---")

split_documents = splitter.split_documents(raw_documents)

# print("\n========== 文档切块与来源保留结果 ==========")
# for idx, doc in enumerate(split_documents, start=1):
#     print(f"\n--- 块编号: {idx} ---")
#     print(f"对象类型: {type(doc).__name__}")
#     print(f"正文: '{doc.page_content}'")
#     print(f"正文长度 (len): {len(doc.page_content)}")
#     print(f"完整 metadata: {doc.metadata}")


# corpus_texts  = [chuck.page_content for chuck in split_documents]

# queries = [
#     "现货商品什么时候发货？",
#     "快递什么时候寄出？"
# ]

# print("正在编码切块向量...")
# document_vectors = embedding_model.encode(
#     corpus_texts,
#     normalize_embeddings=True,
# )

QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："

def build_index(documents):
    """
    构建索引：将文档向量、行ID映射和记录快照封装在一起。
    """
    
    print("正在构建索引 (编码文档向量)...")
    texts  = [chuck.page_content for chuck in documents]
    vectors = embedding_model.encode(
        texts,
        normalize_embeddings=True,
    )
    
    row_to_id = []
    records = {}

    for i, doc in enumerate(documents):
        chunk_id = f"chunk-{i}"
        row_to_id.append(chunk_id)
        records[chunk_id] = {
            "text": doc.page_content,
            "source": doc.metadata.get("source", "未知来源"),
            "start_index": doc.metadata.get("start_index", 0)
        }
    
    return {
        "vectors": vectors,
        "row_to_id": row_to_id,
        "records": records
    }

def retrieve_from_index(query: str, index: dict, top_k: int = 2) -> list[dict]:
    """
    从封装好的索引中检索，不再依赖外部的 split_documents。
    """
    prefixed_query = QUERY_PREFIX + query
    print("正在编码查询向量...")
    query_vector = embedding_model.encode(
        [prefixed_query], 
        normalize_embeddings=True
    )
    similarities = (query_vector @ index["vectors"].T)[0]

    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []
    for i in top_indices:
        chunk_id = index["row_to_id"][i]
        record = index["records"][chunk_id]
        results.append({
            "chunk_id": chunk_id,
            "row_index": int(i),
            "text": record["text"],
            "score": float(similarities[i]),
            "source": record["source"],
            "start_index": record["start_index"]
        })
    
    return results

def rerank_candidates(query: str, candidates: list[dict], top_n: int = 1) -> list[dict]:
    """
    对向量召回候选做重排，返回按 rerank_score 降序排列的前 top_n 条。

    参数:
        query: 用户原始问题（不加检索前缀）
        candidates: 向量召回列表，每条含 chunk_id, text, score, source, start_index
        top_n: 返回前 N 条

    返回:
        新列表，每条保留原字段 + 新增 rerank_score
    """

    if not candidates:
        return []
    
    pairs = [(query, c["text"]) for c in candidates]
    rerank_scores = reranker.predict(pairs)

    scored = []
    for cand, rs in zip(candidates, rerank_scores):
        new_cand = dict(cand) 
        new_cand["rerank_score"] = float(rs)
        scored.append(new_cand)
    
    scored.sort(key=lambda x: x["rerank_score"], reverse=True)

    return scored[:top_n]

def answer(question: str, index: dict, recall_k: int = 3, context_k: int = 1) -> str:
    """
    RAG 完整流程：
        问题 → 向量召回 recall_k 条 → 重排选 context_k 条 → 组装上下文 → 调用 DeepSeek
    """
    print(f"\n{'='*60}")
    print(f"用户问题: {question}")
    print(f"参数: recall_k={recall_k}, context_k={context_k}")
    print(f"{'='*60}")
    
    candidates = retrieve_from_index(question, index, top_k=recall_k)
    print(f"\n向量召回 {len(candidates)} 条候选")
    for i, c in enumerate(candidates, start=1):
        print(f"  {i}. [{c['chunk_id']}] 向量分数: {c['score']:.4f} | {c['source']}")
    
    if not candidates:
        return "未找到相关资料。"
    
    reranked = rerank_candidates(question, candidates, top_n=context_k)
    print(f"\n重排选出 {len(reranked)} 条资料")
    for i, r in enumerate(reranked, start=1):
        print(f"  {i}. [{r['chunk_id']}] 重排分数: {r['rerank_score']:.4f}")
    
    context_parts = []
    for idx, r in enumerate(reranked, start=1):
        context_parts.append(
            f"[{idx}] 来源: {r['source']} | 位置: {r['start_index']} | 内容: {r['text']}"
        )
    context_text = "\n".join(context_parts)

    print(f"\n实际传给模型的完整上下文")
    print("-" * 60)
    print(context_text)
    print("-" * 60)

    prompt = f"""你是一个严谨的客服助手。请严格依据下面提供的资料回答用户问题。

要求：
1. 只使用【参考资料】中的信息作答，不要编造、不要依赖你自己的常识。
2. 每个事实结论后面必须用 [编号] 标注依据，例如 [1]、[2]。
3. 必须保留原文中的适用条件（例如"现货商品"、"预售商品"、"定制商品"、"偏远地区"等）。不得把特定条件下的政策泛化为"所有商品"或"所有情形"。
4. 如果资料不足以回答问题，请明确说明"根据现有资料无法完整回答"，并指出缺少哪方面的信息。

【参考资料】
{context_text}

【用户问题】
{question}
"""
    
    print(f"\n调用 DeepSeek 生成回答...")
    response = llm.invoke(prompt)
    
    return response.content

def run_chroma_experiment(mode: str):
    if mode == "write":
        print("========== 模式: 写入 Chroma ==========")

        index = build_index(split_documents)

        # 从 index 中提取 Chroma 需要的四个列表
        ids = []
        embeddings = index["vectors"].tolist()
        documents = []
        metadatas = []

        for row_id in index["row_to_id"]:
            record = index["records"][row_id]
            ids.append(row_id)
            documents.append(record["text"])
            metadatas.append({
                "source": record["source"],
                "start_index": record["start_index"]
            })
            
        print(f"准备写入 {len(ids)} 条记录到集合...")

        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )
        print(f"写入完成！当前集合记录数: {collection.count()}")
    elif mode == "read":
        print("========== 模式: 读取 Chroma ==========")

        print(f"读取前集合记录数: {collection.count()}")

        # 按 ID 读取
        target_id = "chunk-2"
        record = collection.get(
            ids=[target_id],
            include=["documents", "metadatas", "embeddings"]
        )

        if record and record["ids"]:
            print(f"\n--- 读取成功 ---")
            print(f"读出的切块 ID: {record['ids'][0]}")
            print(f"正文: {record['documents'][0]}")
            
            meta = record["metadatas"][0]
            print(f"来源: {meta.get('source')}")
            print(f"起始位置: {meta.get('start_index')}")
            
            emb = record["embeddings"][0] if record["embeddings"] is not None else None
            if emb is not None:
                print(f"向量维度: {len(emb)}")
            else:
                print("未获取到向量 (检查 include 参数)")
        else:
            print(f"未找到 ID 为 {target_id} 的记录。")

def run_chroma_query(query_text: str, n_results: int = 3, verbose: bool = True) -> list[dict]:
    if verbose:
        print(f"\n========== 模式: Chroma 向量检索 ==========")
        print(f"集合记录数: {collection.count()}")

    query_vector = embedding_model.encode(
        [QUERY_PREFIX + query_text],
        normalize_embeddings=True
    )
    if verbose:
        print(f"查询向量 Shape: {query_vector.shape}")
        print(f"\n正在检索: '{query_text}' (Top {n_results})...")

    query_result = collection.query(
        query_embeddings=query_vector.tolist(),
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    ids = query_result["ids"][0]
    distances = query_result["distances"][0]
    documents = query_result["documents"][0]
    metadatas = query_result["metadatas"][0]

    candidates = []
    for chunk_id, dist, doc, meta in zip(ids, distances, documents, metadatas):
        candidates.append({
            "chunk_id": chunk_id,
            "text": doc,
            "score": 1.0 - float(dist),   # 换算后的余弦相似度
            "source": meta.get("source"),
            "start_index": meta.get("start_index"),
        })
    
    if verbose:
        print("\n--- 检索结果整理 ---")
        for rank, c in enumerate(candidates, start=1):
            print(f"\n排名: {rank}")
            print(f"  切块 ID:  {c['chunk_id']}")
            print(f"  换算后的余弦相似度: {c['score']:.4f}")
            print(f"  来源与位置: {c['source']} (start_index: {c['start_index']})")
            print(f"  正文:     {c['text']}")
    
    return candidates

def run_filter_experiment(query_text: str = "快递什么时候寄出？"):
    print(f"\n{'='*60}")
    print(f"查询: {query_text}")
    print(f"{'='*60}")
    
    # 编码查询向量（一次编码，两组实验复用）
    query_vector = embedding_model.encode(
        [QUERY_PREFIX + query_text],
        normalize_embeddings=True
    )

    # ========== 实验一：先取 Top 2，再 Python 过滤 ==========
    print(f"\n 先取 Top 2（全集合），再由 Python 过滤 source='物流政策'")
    result_no_where = collection.query(
        query_embeddings=query_vector.tolist(),
        n_results=2,
        include=["documents", "metadatas", "distances"],
    )

    ids_1 = result_no_where["ids"][0]
    docs_1 = result_no_where["documents"][0]
    metas_1 = result_no_where["metadatas"][0]
    dists_1 = result_no_where["distances"][0]

    print(f"\n  --- 过滤前（共 {len(ids_1)} 条） ---")
    for cid, doc, meta, dist in zip(ids_1, docs_1, metas_1, dists_1):
        print(f"  [{cid}] source={meta['source']} | similarity={1-dist:.4f}")
        print(f"     正文: {doc}")
    
    filtered = [
        (cid, doc, meta, dist) 
        for cid, doc, meta, dist in zip(ids_1, docs_1, metas_1, dists_1) 
        if meta["source"] == "物流政策"
    ]

    print(f"\n  --- 过滤后（共 {len(filtered)} 条） ---")
    for cid, doc, meta, dist in filtered:
        print(f"  [{cid}] source={meta['source']} | similarity={1-dist:.4f}")
        print(f"     正文: {doc}")
    
    # ========== 实验二：Chroma where 过滤 ==========
    print(f"\n 在 Chroma 查询中限定 where={{'source': '物流政策'}}")
    result_where = collection.query(
        query_embeddings=query_vector.tolist(),
        n_results=2,
        where={"source": "物流政策"},
        include=["documents", "metadatas", "distances"],
    )

    ids_2 = result_where["ids"][0]
    docs_2 = result_where["documents"][0]
    metas_2 = result_where["metadatas"][0]
    dists_2 = result_where["distances"][0]
    
    print(f"\n  --- 返回结果（共 {len(ids_2)} 条） ---")
    for cid, doc, meta, dist in zip(ids_2, docs_2, metas_2, dists_2):
        print(f"  [{cid}] source={meta['source']} | similarity={1-dist:.4f}")
        print(f"     正文: {doc}")

def run_chroma_update(target_id: str = "chunk-2"):
    print(f"\n{'='*60}")
    print(f"========== 模式: 更新 Chroma 记录 ==========")
    print(f"{'='*60}")

    old_record = collection.get(
        ids=[target_id],
        include=["documents", "metadatas", "embeddings"],
    )

    if not old_record["ids"]:
        print(f" 未找到 {target_id}，请先运行 write 模式。")
        return
    
    old_text = old_record["documents"][0]
    old_metadata = old_record["metadatas"][0]
    old_vector = np.array(old_record["embeddings"][0], dtype=np.float32)

    print(f"\n--- 更新前 ---")
    print(f"集合记录数: {collection.count()}")
    print(f"正文: {old_text}")
    print(f"来源与位置: {old_metadata.get('source')} (start_index: {old_metadata.get('start_index')})")
    print(f"旧向量维度: {old_vector.shape}")

    new_text = old_text.replace("48小时内发货", "24小时内发货")
    if new_text == old_text:
        print(" 未发生替换，检查原正文是否包含'48小时内发货'。")
        return
    print(f"\n替换后的新正文: {new_text}")

    print(f"\n正在编码新正文向量...")
    new_vector = embedding_model.encode(
        [new_text],
        normalize_embeddings=True,
    )[0]
    print(f"新向量维度: {new_vector.shape}")

    collection.update(
        ids=[target_id],
        documents=[new_text],
        embeddings=[new_vector.tolist()],
        metadatas=[old_metadata],
    )

    updated_record = collection.get(
        ids=[target_id],
        include=["documents", "metadatas", "embeddings"],
    )

    saved_text = updated_record["documents"][0]
    saved_metadata = updated_record["metadatas"][0]
    saved_vector = np.array(updated_record["embeddings"][0], dtype=np.float32)

    print(f"\n--- 更新后 ---")
    print(f"集合记录数: {collection.count()}")
    print(f"正文: {saved_text}")
    print(f"来源与位置: {saved_metadata.get('source')} (start_index: {saved_metadata.get('start_index')})")
    print(f"保存的向量维度: {saved_vector.shape}")

    is_consistent = np.allclose(saved_vector, new_vector, atol=1e-6)
    print(f"\n保存的向量是否与本次计算的新向量一致: {is_consistent}")
    
    vector_changed = not np.allclose(saved_vector, old_vector, atol=1e-6)
    print(f"向量是否与旧向量不同（确认替换发生过）: {vector_changed}")

EVAL_CASES = [
    ("普通商品签收后几天内能申请退货？", "chunk-0"),
    ("定制商品有质量问题怎么办？", "chunk-1"),
    ("快递什么时候寄出？", "chunk-2"),
    ("偏远地区配送预计需要多久？", "chunk-3"),
    ("电子发票发送到哪里？", "chunk-4"),
]

def evaluate_retrieval(mode: str = "vector", recall_k: int = 3, context_k: int = 1):
    """
    mode="vector"：纯向量 Top recall_k → 重排 Top context_k
    mode="hybrid"：BM25 Top 2 + 向量 Top 3 → RRF Top 3 → 重排 Top context_k
    """
    print(f"\n{'='*60}")
    print(f" 评估配置: recall_k={recall_k}, context_k={context_k}")
    print(f"{'='*60}")

    recall_hits = 0
    rerank_hits = 0
    n = len(EVAL_CASES)

    for i, (question, target_id) in enumerate(EVAL_CASES, start=1):
        print(f"\n--- 用例 {i}: {question} ---")
        print(f"  目标 ID: {target_id}")

        if mode == "vector":
            candidates = run_chroma_query(question, n_results=recall_k, verbose=False)
            candidate_ids = [c["chunk_id"] for c in candidates]
            print(f"  向量候选 IDs: {candidate_ids}")
        else:
            candidates, bm25_ids, vector_ids = hybrid_retrieve(
                question, bm25_k=2, vector_k=3, fusion_k=3
            )
            candidate_ids = [c["chunk_id"] for c in candidates]
            print(f"  BM25 原始 IDs: {bm25_ids}")
            print(f"  向量原始 IDs: {vector_ids}")
            print(f"  RRF 融合 IDs: {candidate_ids}")

        recall_hit = target_id in candidate_ids
        if recall_hit:
            recall_hits += 1
        print(f"  召回命中: {'正确' if recall_hit else '错误'}")
    
        reranked = rerank_candidates(question, candidates, top_n=context_k)
        top1_id = reranked[0]["chunk_id"] if reranked else None
        rerank_hit = (top1_id == target_id)
        if rerank_hit:
            rerank_hits += 1
        print(f"  重排 Top 1: {top1_id}")
        print(f"  重排 Top 1 命中: {'正确' if rerank_hit else '错误'}")
    
    print(f"\n{'='*60}")
    print(f"  汇总 recall_k={recall_k}:")
    print(f"  召回命中:        {recall_hits}/{n}")
    print(f"  重排 Top 1 命中: {rerank_hits}/{n}")
    print(f"{'='*60}")
    
    return recall_hits, rerank_hits

# def rerank_demo(question: str, index: dict, top_k: int = 3):
#     """
#     向量召回 Top K → 构造 pair → 重排打分。
#     """
#     print(f"\n{'='*60}")
#     print(f"用户原始问题: {question}")
#     print(f"{'='*60}")

#     candidates = retrieve_from_index(question, index, top_k=top_k)

#     print(f"\n向量召回 {len(candidates)} 个候选")
#     for rank, c in enumerate(candidates, start=1):
#         print(f"  排名 {rank} | 切块ID: {c['chunk_id']} | 向量分数: {c['score']:.4f}")
#         print(f"    正文: {c['text']}")
    
#     pairs = [(question, c["text"]) for c in candidates]

#     print(f"\n构造 {len(pairs)} 个重排输入对")
#     for i, (q, t) in enumerate(pairs):
#         print(f"  pair[{i}]: (query='{q}', text='{t}')")
    
#     print(f"\n调用 reranker.predict()")
#     rerank_scores = reranker.predict(pairs)

#     print(f"\n结果汇总（按原候选顺序）")
#     print(f"{'-'*60}")
#     aa = zip(candidates, rerank_scores)
#     for rank, (c, rs) in enumerate(zip(candidates, rerank_scores), start=1):
#         print(f"排名: {rank}")
#         print(f"  切块ID:   {c['chunk_id']}")
#         print(f"  向量分数: {c['score']:.4f}  (来自 bge-small-zh)")
#         print(f"  重排分数: {float(rs):.4f}  (来自 bge-reranker-base)")
#         print(f"  来源:     {c['source']} | 起始位置: {c['start_index']}")
#         print(f"  正文:     {c['text']}")
#         print()
    
#     return candidates, rerank_scores

snapshot = collection.get(
    include=["documents", "metadatas"]
)

snapshot_ids = snapshot["ids"]
snapshot_docs = snapshot["documents"]
snapshot_metas = snapshot["metadatas"]

print(f"\n{'='*60}")
print(f"从 Chroma 读取到 {len(snapshot_ids)} 条记录")
print(f"{'='*60}")
print("--- 读取顺序（必须建立映射，不能假定是 chunk-0/1/2/...） ---")
for i, cid in enumerate(snapshot_ids):
    print(f"  BM25 行号 {i} → 切块 {cid} | {snapshot_docs[i]}")

tokenized_corpus = [jieba.lcut(doc) for doc in snapshot_docs]
bm25 = BM25Okapi(tokenized_corpus)

def bm25_retrieve(query: str, top_k: int = 2) -> list[dict]:
    """
    BM25 检索：过滤 score>0，按分数降序取 Top K。
    返回结构与 Chroma 检索的 run_chroma_query 对齐，方便对比。
    """
    tokenized_query = jieba.lcut(query)

    scores = bm25.get_scores(tokenized_query)

    candidates = []
    for row_idx, score in enumerate(scores):
        if score > 0:
            candidates.append((row_idx, float(score)))
    
    # 按分数降序
    candidates.sort(key=lambda x: x[1], reverse=True)
    top = candidates[:top_k]
    
    results = []
    for row_idx, score in top:
        results.append({
            "chunk_id": snapshot_ids[row_idx],   # 用映射，不用 row_idx 当 chunk_id
            "text": snapshot_docs[row_idx],
            "source": snapshot_metas[row_idx].get("source"),
            "start_index": snapshot_metas[row_idx].get("start_index"),
            "score": score,                       # BM25 自己的分数
        })
    
    return results

def merge_candidates(*candidate_lists):
    """
    按 chunk_id 合并多路候选，去重但保持首次出现的顺序。
    """
    seen = set()
    merged = []
    for candidates in candidate_lists:
        for r in candidates:
            if r["chunk_id"] not in seen:
                seen.add(r["chunk_id"])
                merged.append(r)
    return merged

def run_merge_check(query: str):
    print(f"\n{'='*60}")
    print(f"查询: {query}")
    print(f"{'='*60}")

    # ========== 配置 A：BM25 Top 2 + 向量 Top 2 ==========
    bm25_a = bm25_retrieve(query, top_k=2)
    vec_a = run_chroma_query(query, n_results=2, verbose=False)
    merged_a = merge_candidates(bm25_a, vec_a)
    merged_a_ids = [r["chunk_id"] for r in merged_a]

    print(f"\n【配置 A】BM25 Top 2 + 向量 Top 2")
    print(f"  BM25 候选 ID:    {[r['chunk_id'] for r in bm25_a]}")
    print(f"  向量候选 ID:     {[r['chunk_id'] for r in vec_a]}")
    print(f"  合并后的候选 ID: {merged_a_ids}")
    print(f"  是否包含 chunk-2: {'chunk-2' in merged_a_ids}")

    # ========== 配置 B：BM25 Top 2 + 向量 Top 3 ==========
    bm25_b = bm25_retrieve(query, top_k=2)
    vec_b = run_chroma_query(query, n_results=3, verbose=False)
    merged_b = merge_candidates(bm25_b, vec_b)
    merged_b_ids = [r["chunk_id"] for r in merged_b]

    print(f"\n【配置 B】BM25 Top 2 + 向量 Top 3")
    print(f"  BM25 候选 ID:    {[r['chunk_id'] for r in bm25_b]}")
    print(f"  向量候选 ID:     {[r['chunk_id'] for r in vec_b]}")
    print(f"  合并后的候选 ID: {merged_b_ids}")
    print(f"  是否包含 chunk-2: {'chunk-2' in merged_b_ids}")

    return merged_a_ids, merged_b_ids

def rrf_fuse(bm25_results, vector_results, rank_constant=60, top_n=3):
    """
    Reciprocal Rank Fusion (RRF)
    对两路检索结果按排名计算融合分数，并返回 Top N。
    """
    chunk_map = {}

    # 处理 BM25 结果
    for rank, item in enumerate(bm25_results, start=1):
        cid = item["chunk_id"]
        chunk_map[cid] = {
            "chunk_id": cid,
            "text": item["text"],
            "source": item.get("source"),
            "start_index": item.get("start_index"),
            "bm25_rank": rank,
            "vector_rank": None,
            "rrf_score": 1.0 / (rank_constant + rank)
        }
    
    # 处理向量结果
    for rank, item in enumerate(vector_results, start=1):
        cid = item["chunk_id"]
        if cid in chunk_map:
            chunk_map[cid]["vector_rank"] = rank
            chunk_map[cid]["rrf_score"] += 1.0 / (rank_constant + rank)
        else:
            chunk_map[cid] = {
                "chunk_id": cid,
                "text": item["text"],
                "source": item.get("source"),
                "start_index": item.get("start_index"),
                "bm25_rank": None,
                "vector_rank": rank,
                "rrf_score": 1.0 / (rank_constant + rank)
            }
    
    merged_results = list(chunk_map.values())
    # 排序规则：先按 rrf_score 降序，分数相同时按 chunk_id 升序
    merged_results.sort(key=lambda x: (-x["rrf_score"], x["chunk_id"]))

    return merged_results[:top_n]
    
def run_rrf_experiment(query: str, bm25_k=2, vector_k=3, fuse_top_n=3):
    print(f"\n{'='*70}")
    print(f" 查询: {query}")
    print(f" 配置: BM25 Top {bm25_k} + 向量 Top {vector_k} -> RRF 融合 Top {fuse_top_n}")
    print(f"{'='*70}")

    bm25_res = bm25_retrieve(query, top_k=bm25_k)
    vec_res = run_chroma_query(query, n_results=vector_k, verbose=False)

    print(f"  BM25 候选:  {[(r['chunk_id'], i+1) for i, r in enumerate(bm25_res)]}")
    print(f"  向量候选:   {[(r['chunk_id'], i+1) for i, r in enumerate(vec_res)]}")

    fused = rrf_fuse(bm25_res, vec_res, rank_constant=60, top_n=fuse_top_n)

    print(f"\n  {'切块ID':<10} | {'BM25排名':<8} | {'向量排名':<8} | {'RRF分数':<10}")
    print(f"  {'-'*10}-+-{'-'*8}-+-{'-'*8}-+-{'-'*10}")

    for r in fused:
        b_rank = str(r['bm25_rank']) if r['bm25_rank'] is not None else "-"
        v_rank = str(r['vector_rank']) if r['vector_rank'] is not None else "-"
        print(f"  {r['chunk_id']:<10} | {b_rank:<8} | {v_rank:<8} | {r['rrf_score']:.6f}")
        
    print(f"\n  --- 融合后的正文详情 ---")
    for r in fused:
        print(f"  [{r['chunk_id']}] 来源: {r['source']} | 正文: {r['text']}")

def hybrid_retrieve(query: str, bm25_k: int = 2, vector_k: int = 3, fusion_k: int = 3):
    """
    混合召回：BM25 + 向量 → RRF 融合 → 返回融合后的候选列表。
    同时返回两路原始 ID，方便定位资料在哪一步进入或丢失。
    """
    bm25_res = bm25_retrieve(query, top_k=bm25_k)
    vec_res = run_chroma_query(query, n_results=vector_k, verbose=False)
    
    fused = rrf_fuse(bm25_res, vec_res, rank_constant=60, top_n=fusion_k)

    bm25_ids = [r["chunk_id"] for r in bm25_res]
    vector_ids = [r["chunk_id"] for r in vec_res]
    return fused, bm25_ids, vector_ids

if __name__ == "__main__":
    questions = [
        "现货商品什么时候发货？",
        "快递什么时候寄出？",
    ]

    mode = "eval"
    if mode == "eval":
        # 基线：纯向量 Top 3 → 重排 Top 1
        evaluate_retrieval(mode="vector", recall_k=3, context_k=1)

        # 混合：BM25 Top2 + 向量 Top3 → RRF Top3 → 重排 Top1
        evaluate_retrieval(mode="hybrid", context_k=1)

    # for question in questions:
    #     run_rrf_experiment(question)

        # run_merge_check(question)

        # print(f"\n{'='*60}")
        # print(f"   查询: {question}")
        # print(f"   jieba 分词: {jieba.lcut(question)}")
        # print(f"{'='*60}")
        
        # # ----- BM25 检索 -----
        # print(f"\n【BM25 检索 · Top 2】")
        # bm25_results = bm25_retrieve(question, top_k=2)
        # if not bm25_results:
        #     print("    没有切块得分 > 0，BM25 返回空结果。")
        # for rank, r in enumerate(bm25_results, start=1):
        #     print(f"  排名: {rank} | 切块ID: {r['chunk_id']} | BM25分数: {r['score']:.4f}")
        #     print(f"    正文: {r['text']}")
        
        # # ----- Chroma 向量检索 -----
        # print(f"\n【Chroma 向量检索 · Top 2】")
        # vec_results = run_chroma_query(question, n_results=2, verbose=False)
        # for rank, r in enumerate(vec_results, start=1):
        #     print(f"  排名: {rank} | 切块ID: {r['chunk_id']} | 余弦相似度: {r['score']:.4f}")
        #     print(f"    正文: {r['text']}")

# if __name__ == "__main__":
    # mode = "write"
    # mode = "read"
    # run_chroma_experiment(mode)

    # mode = "query"
    
    # if mode == "query":
    #     run_chroma_query("快递什么时候寄出？", n_results=3)

    # mode = "update"
    # if mode == "update":
    #     run_chroma_update("chunk-2")

    # mode = "eval"
    # if mode == "eval":
    #     evaluate_retrieval(recall_k=2, context_k=1)
    #     evaluate_retrieval(recall_k=3, context_k=1)

    # run_filter_experiment("快递什么时候寄出？")   

    # test_query = "快递什么时候寄出？"

    # index = build_index(split_documents)

    # # 实验一：recall_k=3, context_k=1
    # print("\n" + "█" * 60)
    # print("█ 实验一: recall_k=3, context_k=1")
    # print("█" * 60)
    # ans1 = answer(test_query, index, recall_k=3, context_k=1)
    # print(f"\n 最终回答:\n{ans1}")
    
    # # 实验二：recall_k=2, context_k=1
    # print("\n" + "█" * 60)
    # print("█ 实验二: recall_k=2, context_k=1")
    # print("█" * 60)
    # ans2 = answer(test_query, index, recall_k=2, context_k=1)
    # print(f"\n 最终回答:\n{ans2}")

    # for label, top_k in [("实验一", 3), ("实验二", 2)]:
    #     print("\n" + "#" * 60)
    #     print(f"# {label}: 向量召回 top_k={top_k} → 重排 top_n=1")
    #     print("#" * 60)
        
    #     # 1. 向量召回
    #     candidates = retrieve_from_index(test_query, index, top_k=top_k)
    #     print(f"\n【召回候选池】共 {len(candidates)} 条")
    #     for rank, c in enumerate(candidates, start=1):
    #         print(f"  {rank}. [{c['chunk_id']}] 向量分数: {c['score']:.4f}")
    #         print(f"     {c['text']}")
        
    #     # 2. 重排
    #     reranked = rerank_candidates(test_query, candidates, top_n=1)
        
    #     # 3. 打印重排结果（注意打印完整列表，而不只是 top1）
    #     #    为了观察排序，我们内部先跑一次 top_n=len(candidates)
    #     reranked_full = rerank_candidates(test_query, candidates, top_n=len(candidates))
    #     print(f"\n【重排后的完整顺序】")
    #     for rank, r in enumerate(reranked_full, start=1):
    #         print(f"  {rank}. [{r['chunk_id']}] 向量分数: {r['score']:.4f} | 重排分数: {r['rerank_score']:.4f}")
    #         print(f"     来源: {r['source']} | 正文: {r['text']}")
        
    #     # 4. 最终选中
    #     print(f"\n【最终选中】")
    #     final = reranked[0]
    #     print(f"  [{final['chunk_id']}] 重排分数: {final['rerank_score']:.4f}")
    #     print(f"  正文: {final['text']}")


#     test_query = "快递什么时候寄出？"
    
#     # 1. 构建索引
#     index = build_index(split_documents)
    
#     print("\n" + "="*50)
#     print("【第一次检索】反转前")
#     print("="*50)
#     results_before = retrieve_from_index(test_query, index, top_k=3)
#     for rank, r in enumerate(results_before, start=1):
#         print(f"排名: {rank} | 向量行号: {r['row_index']} | 切块ID: {r['chunk_id']} | 得分: {r['score']:.4f}")
#         print(f"  来源: {r['source']} | 起始位置: {r['start_index']}")
#         print(f"  正文: {r['text']}\n")
        
#     # 2. 执行故障注入（反转外部列表）
#     print("="*50)
#     print("【故障注入】执行 split_documents.reverse()")
#     print("="*50)
#     split_documents.reverse()
    
#     # 3. 再次检索（使用同一索引）
#     print("\n" + "="*50)
#     print("【第二次检索】反转后")
#     print("="*50)
#     results_after = retrieve_from_index(test_query, index, top_k=3)
#     for rank, r in enumerate(results_after, start=1):
#         print(f"排名: {rank} | 向量行号: {r['row_index']} | 切块ID: {r['chunk_id']} | 得分: {r['score']:.4f}")
#         print(f"  来源: {r['source']} | 起始位置: {r['start_index']}")
#         print(f"  正文: {r['text']}\n")
        
#     # 4. 对比两次结果
#     print("="*50)
#     print("【对比验证】")
#     print("="*50)
#     if results_before == results_after:
#         print("两次检索结果完全一致！索引绑定修复成功。")
#     else:
#         print("两次结果不一致，索引仍有绑定问题。")
    
#     rerank_demo(
#         question="快递什么时候寄出？",
#         index=index,
#         top_k=3
#     )

# def vector_retrieve(query: str, top_k: int = 2) -> list[dict]:
#     """
#     向量检索：只编码当前查询，复用已计算的文档向量，计算相似度并返回 Top K。
#     """
#     prefixed_query = QUERY_PREFIX + query

#     print("正在编码查询向量...")
#     query_vector = embedding_model.encode(
#         [prefixed_query], 
#         normalize_embeddings=True
#     )

#     similarities = (query_vector @ document_vectors.T)[0]

#     top_indices = np.argsort(similarities)[::-1][:top_k]

#     results = []
#     for i in top_indices:
#         chunk = split_documents[i]
#         results.append({
#             "chunk_id": int(i),
#             "text": chunk.page_content,
#             "score": float(similarities[i]),
#             "source": chunk.metadata.get("source", "未知来源"),
#             "start_index": chunk.metadata.get("start_index", 0)
#         })
    
#     return results

# if __name__ == "__main__":
#     test_query = "快递什么时候寄出？"

#     split_documents.reverse()

#     print("\n--- 反转后的切块顺序 ---")
#     for i, chunk in enumerate(split_documents):
#         print(f"  索引 {i}: {chunk.page_content} (来源: {chunk.metadata.get('source')})")
    
#     print("\n--- 执行检索 (top_k=3) ---")
#     results = vector_retrieve(test_query, top_k=3)

#     for rank, r in enumerate(results, start=1):
#         print(f"\n[排名 {rank}] chunk_id: {r['chunk_id']} | 得分: {r['score']:.4f}")
#         print(f"  来源: {r['source']}")
#         print(f"  正文: {r['text']}")
    
    # for k in [2, 3]:
    #     print(f"\n{'='*55}")
    #     print(f"查询: '{test_query}' (Top K = {k})")
    #     print(f"{'='*55}")
        
    #     results = vector_retrieve(test_query, top_k=k)
        
    #     for rank, r in enumerate(results, start=1):
    #         print(f"[排名 {rank}] chunk_id: {r['chunk_id']} | 得分: {r['score']:.4f}")
    #         print(f"  来源: {r['source']} | 起始位置: {r['start_index']}")
    #         print(f"  正文: {r['text']}\n")






# prefixed_queries = [prefix + q for q in queries]

# print("正在编码查询向量...")
# query_vectors = embedding_model.encode(
#     prefixed_queries, 
#     normalize_embeddings=True
# )

# # 5. 计算相似度 (矩阵乘法)
# # query_vectors 形状为 (2, 512)，document_vectors 形状为 (5, 512)
# # document_vectors.T 形状为 (512, 5)，相乘后 similarities 形状为 (2, 5)
# similarities = query_vectors @ document_vectors.T

# print("\n========== 向量形状 ==========")
# print("文档向量 Shape:", document_vectors.shape)
# print("查询向量 Shape:", query_vectors.shape)
# print("相似度矩阵 Shape:", similarities.shape)

# print("\n========== 相似度计算结果 ==========")
# for i, query in enumerate(queries):
#     print(f"\n 问题 [{i+1}]: {query}")
#     scores = similarities[i]
    
#     # 遍历 5 个切块，结合得分打印
#     for j, score in enumerate(scores):
#         chunk = split_documents[j]
#         print(f"  -> 切块 {j} | 相似度得分: {score:.4f}")
#         print(f"     正文: {chunk.page_content}")
#         print(f"     来源: {chunk.metadata.get('source')}")

# tokenized_corpus = [jieba.lcut(doc) for doc in corpus]

# # print("\n========== 切块后的语料分词列表 ==========")
# # for i, tokens in enumerate(tokenized_corpus):
# #     print(f"切块 {i}: {tokens}")

# bm25 = BM25Okapi(tokenized_corpus)

# # queries = [
# #     "签收",
# #     "退货",
# # ]

# # for query in queries:
# #     print(f"\n{'='*40}")
# #     print(f"当前查询原文: '{query}'")
    
# #     # 查询分词
# #     tokenized_query = jieba.lcut(query)
# #     print(f"查询分词后: {tokenized_query}")
    
# #     # 获取所有切块的原始得分
# #     doc_scores = bm25.get_scores(tokenized_query)
# #     print(f"所有切块得分: {doc_scores}")
    
# #     # 打印得分大于 0 的切块及其来源信息
# #     print("检索命中结果 (score > 0):")
# #     has_results = False
# #     for i, score in enumerate(doc_scores):
# #         if score > 0:
# #             has_results = True
# #             chunk = split_documents[i]
# #             print(f"  -> 切块 {i} (得分: {score:.4f})")
# #             print(f"     正文: {chunk.page_content}")
# #             print(f"     来源: {chunk.metadata}")
            
# #     if not has_results:
# #         print("  -> 没有找到得分大于 0 的切块。")

# # print(f"\n{'='*40}")
# # print("签收的 IDF：", bm25.idf.get("签收"))
# # print("退货的 IDF：", bm25.idf.get("退货"))

# def retrieve(query: str, top_k: int = 2) -> list[dict]:
#     """
#     根据查询词检索相关文档。
#     只保留得分 > 0 的文档，按得分降序排列，最多返回 top_k 条。
#     """
#     tokenized_query = jieba.lcut(query)
#     scores = bm25.get_scores(tokenized_query)

#     results = []
#     for i, score in enumerate(scores):
#         if score > 0:
#             chunk = split_documents[i]
#             results.append(
#                 {
#                     "chunk_id": i,
#                     "text": chunk.page_content,
#                     "score": float(score),
#                     "source": chunk.metadata.get("source", "未知来源"),
#                     "start_index": chunk.metadata.get("start_index", 0)
#                 }
#             )
    
#     results.sort(key=lambda x: x["score"], reverse=True)

#     return results[:top_k]

# def answer(question: str):
#     """
#     接收用户问题，执行检索，组装上下文，调用大模型生成回答。
#     """
#     print(f"\n{'='*50}")
#     print(f"用户提问: {question}")
    
#     # 1. 检索
#     retrieved_docs = retrieve(question, top_k=2)
    
#     print("\n--- [检索结果] ---")
#     for r in retrieved_docs:
#         print(f"  [Chunk {r['chunk_id']}] 得分: {r['score']:.4f} | 来源: {r['source']} | 位置: {r['start_index']}")
#         print(f"  内容: {r['text']}")
        
#     # 2. 处理检索为空的情况
#     if not retrieved_docs:
#         return "未找到相关资料。"
        
#     # 3. 组装上下文
#     context_parts = []
#     for idx, r in enumerate(retrieved_docs, start=1):
#         # 格式: [1] 来源: 退货政策 | 位置: 0 | 内容: ...
#         context_parts.append(f"[{idx}] 来源: {r['source']} | 位置: {r['start_index']} | 内容: {r['text']}")
    
#     context_text = "\n".join(context_parts)
    
#     print("\n--- [实际传给模型的资料上下文] ---")
#     print(context_text)
    
#     # 4. 编写 Prompt
#     prompt = f"""你是一个专业的客服助手。请严格根据以下提供的资料来回答用户的问题。
# 如果资料中无法得出完整答案，请明确说明“根据现有资料无法回答该问题”，不要编造。
# 在回答时，请使用资料片段的编号（例如 [1]、[2]）来标注你的结论依据。

# 【参考资料】
# {context_text}

# 【用户问题】
# {question}
# """
    
#     # 5. 调用大模型
#     print("\n--- [正在调用 DeepSeek 生成回答...] ---")
#     response = llm.invoke(prompt)
    
#     return response.content

# if __name__ == "__main__":
#     test_question = "快递什么时候寄出？"
#     final_answer = answer(test_question)
    
#     print("\n--- [最终回答] ---")
#     print(final_answer)

# if __name__ == "__main__":
#     queries = [
#         "windy London",
#         "volcano",
#         "windy weather"
#     ]
    
#     for q in queries:
#         print(f"\n查询: '{q}'")
#         results = retrieve(q, top_k=2)
        
#         if not results:
#             print("未找到结果 (返回 [])")
#         else:
#             for r in results:
#                 print(f"doc_id: {r['doc_id']}, score: {r['score']:.4f}, text: '{r['text']}'")

# query = "volcano"
# tokenized_query = query.split(" ")

# print("查询分词：", tokenized_query)

# doc_scores = bm25.get_scores(tokenized_query)
# # array([0.        , 0.93729472, 0.        ])

# bm25.get_top_n(tokenized_query, corpus, n=1)
# # ['It is quite windy in London']


# for text, score in zip(corpus, doc_scores):
#     print("分数：", float(score), "原文：", text)

# print("Top 1：", bm25.get_top_n(tokenized_query, corpus, n=1))