# 04 · Memory / Context

## 实现什么

`memory_rebuild.py` 用一个命令行程序演示三类记忆如何各司其职，重点是**长期资料、会话历史、会话归属**三者的边界：

- **长期资料（Store）**：`("users", user_id) / "profile"` 存 `training_code`、`cabinet`。`update_profile` 用合并写回，只改传入字段，其余字段保留。
- **会话状态（Checkpointer）**：`thread_id` 维度的消息历史 + 自定义 `summary` 字段。
- **滚动摘要**：`call_model` 之后判断消息数超过 6 就进 `summarize_conversation`；节点生成**完整的新摘要**（不是增量），并用 `RemoveMessage` 删掉除最后两条之外的历史，控制上下文长度而不丢事实。
- **按需拼装输入**：每次调用模型时临时拼两条 `SystemMessage`（用户资料 + 已有摘要）再拼真实消息，持久化的 state 里不写入这些系统消息，所以摘要不会污染对话。
- **归属检查**：`thread_owners` 命名空间记录会话的首次使用者；`user-b` 拿着 `session-1` 来访问会被 `PermissionError` 拒绝，拒绝发生在打开 checkpointer 之前，状态完全不变。
- **懒加载模型**：`get_model()` 复用单例，避免每次调用重建客户端。

## 依赖

```bash
pip install -r requirements.txt
```

## 运行

```bash
python memory_rebuild.py init
python memory_rebuild.py chat user-a session-1 "我的训练代号是什么？"
python memory_rebuild.py chat user-a session-1 "再确认一次，我的资料柜编号是多少？"
python memory_rebuild.py set-code user-a 银杉900
python memory_rebuild.py test-owner
```

数据库落在本目录：`memory_rebuild_store.sqlite`（资料 + 归属）和 `memory_rebuild_ckpt.sqlite`（会话检查点）。

## 验证

- `init` 打印 user-a 为 `{'training_code': '银杉627', 'cabinet': 'K-417'}`，user-b 为 `{'training_code': '白鹭205', 'cabinet': 'L-302'}`。
- `set-code user-a 银杉900` 之后：`training_code` 变了、`cabinet` 仍是 `K-417`、`user-b` 完全没有被动过——一次性验证"局部更新"和"用户隔离"。
- 连续 `chat` 几轮，消息数超过 6 后会打印新摘要，结束后消息数回落到 2 条左右。
- `test-owner` 的最后四行应为 `rejected: True`、`messages 一致: True`、`summary 一致: True`、`owner 一致: True`。
- 若从未跑过 chat 就执行 `test-owner`，脚本会提示"session-1 无历史消息"，先补两轮再测。

## 参考

- LangGraph 短期记忆与持久化：https://langchain-ai.github.io/langgraph/
- LangGraph Store（跨会话长期记忆）：https://langchain-ai.github.io/langgraph/
- `langgraph-checkpoint-sqlite`（SqliteSaver / SqliteStore）：https://pypi.org/project/langgraph-checkpoint-sqlite/
- LangChain 消息裁剪与 `RemoveMessage`：https://python.langchain.com/docs/how_to/message_history/
