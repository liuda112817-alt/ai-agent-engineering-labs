# 03 · RAG Engineering

## 实现什么

`main.py` 是一条可以单独调试每一环的 RAG 流水线，四个子命令对应四个步骤：

| 命令 | 做什么 |
| --- | --- |
| `ingest` | 读 `docs/*.txt` → `RecursiveCharacterTextSplitter`（`chunk_size=40`、`overlap=0`、记录 `start_index`）→ BGE 编码 → 写入本地 Chroma；写入前先删掉旧记录，避免重复入库 |
| `inspect` | 打印集合记录数，并单独取 `chunk-0` 看正文、来源、起始位置和向量维度，用来确认"确实存进去了" |
| `query` | 只做向量召回，打印 top-k 的 id、分数、来源、位置，用来单独评估召回质量 |
| `ask` | 召回 3 条 → `bge-reranker-base` 重排 → 取 1 条进上下文 → 生成带引用编号的回答 |

几条刻意写进提示词的约束：

- 只允许用【参考资料】作答，不允许用模型常识补全；
- 每个结论后必须标 `[1]` 这类依据编号；
- 必须保留"显示器""耳机""办公区域"这类**适用条件**，不许把局部规则泛化成"所有设备"；
- 资料不够时明确说"根据现有资料无法回答该问题"，并指出缺什么。

`docs/` 下的三份文本是最小语料，缺了它们 `ingest` 会直接空跑返回：

- `借用规则.txt`：显示器 14 天、耳机仅限办公区域
- `归还规则.txt`：要交回电源线与转接头、损坏先登记
- `故障处理.txt`：提交维修工单、可申请替代设备

## 依赖

```bash
pip install -r requirements.txt
```

首次运行会下载 `BAAI/bge-small-zh-v1.5`（512 维）和 `BAAI/bge-reranker-base`，需要联网，之后走本机 HuggingFace 缓存。

## 运行

```bash
cd 03_rag
python main.py ingest
python main.py inspect
python main.py query "显示器最多能借多久"
python main.py ask "耳机可以带回家用吗"
```

## 验证

- `inspect` 显示记录数大于 0，且 `chunk-0` 的向量维度为 512。
- `query "显示器最多能借多久"` 的 top-1 应落在 `借用规则`，`start_index=0`。
- `ask "耳机可以带回家用吗"` 的回答必须带上"仅限办公区域"这一条件并标注依据编号；如果它答成"可以"，说明上下文或提示词约束失效。
- `ask "年假有几天"` 应回答"根据现有资料无法回答"，而不是编一个天数——这是最直接的幻觉检查。
- 反复执行 `ingest` 后 `inspect` 的记录数不应翻倍，说明清理旧记录生效。

## 参考

- Chroma 官方文档（PersistentClient、collection 配置）：https://docs.trychroma.com/
- Sentence-Transformers 官方文档（SentenceTransformer / CrossEncoder）：https://www.sbert.net/
- BGE 中文向量模型卡：https://huggingface.co/BAAI/bge-small-zh-v1.5
- BGE 重排模型卡：https://huggingface.co/BAAI/bge-reranker-base
- LangChain 递归字符切分器：https://python.langchain.com/docs/how_to/recursive_text_splitter/
