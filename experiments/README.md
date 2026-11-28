# experiments

这里放的是过程练习，逐条验证某个单点结论，**不是**四个阶段的可复现作品。想跑通主干，请回 `01_` ~ `04_` 目录。

| 脚本 | 在验证什么 | 运行 |
| --- | --- | --- |
| `get_horoscope.py` | 最小的单工具调用：`tools` 声明 → 模型返回 `function_call` → 本地执行 → 回填结果 | `python get_horoscope.py` |
| `langgraph_lab.py` | LangGraph 基础：`MessagesState`、`ToolNode`、`GraphRecursionError`、`InMemorySaver` 与 `SqliteSaver`、`interrupt` / `Command` 的对比 | `python langgraph_lab.py` |
| `rag_lab.py` | 检索方式对比：向量召回 vs BM25（jieba 分词）vs 混合，以及 `chroma_lab_data` 独立库的入库与查询 | `python rag_lab.py` |
| `memory_lab.py` | 记忆的多种写法：`trim_messages` 按 token 裁剪、`InMemoryStore` / `SqliteStore`、工具内注入用户资料（`InjectedToolArg` / `ToolRuntime`）、`create_agent` | `python memory_lab.py` |

依赖见 `requirements.txt`，是这几个脚本的合集，按需装。

生成的 `chroma_lab_data/`、`*.sqlite` 都在 `.gitignore` 里，不会入库。
