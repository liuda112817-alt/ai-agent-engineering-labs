# 02 · LangGraph

## 实现什么

`langgraph_inventory_lab.py` 把 01 阶段手写的循环换成一张状态图，重点在**可控的暂停和可恢复的状态**：

- **`model` 节点**：`llm.bind_tools(...)` 之后 invoke 当前 messages，模型输出（可能带 `tool_calls`）写回 `messages`。
- **`tools` 节点**：不用预置 `ToolNode`，自己遍历 `tool_calls`；工具不存在或抛异常都包装成 `ToolMessage`，并用 `status="error"` 标记，图继续往下走而不是中断。
- **`pause_before_tools` 节点**：`interrupt()` 在真正执行工具之前停下，把待执行的 `tool_calls` 一并抛给调用方；恢复时 `Command(resume=...)` 的返回值会从这里继续。
- **条件边**：`route_after_reply` 判断最后一条消息有没有 `tool_calls`，有就去暂停节点，没有就 `END`。
- **检查点**：`SqliteSaver` 持久化每个超级步。进程退出后重新运行，`get_state(config).next` 还能看到停在 `pause_before_tools`，直接发恢复信号就能继续。
- **入口自适应**：`__main__` 先读检查点，有中断就恢复，没有就发起一轮新对话（`thread_id` 固定为 `inventory-final-1`）。

## 依赖

```bash
pip install -r requirements.txt
```

## 运行

```bash
python langgraph_inventory_lab.py
```

首次运行会看到：启动 → 模型决定调工具 → 暂停并打印 `__interrupt__` → 自动发恢复信号 → 打印完整消息链。

想从空白状态重来，删掉本目录下的 `langgraph_inventory_checkpoints.sqlite` 再运行即可。

## 验证

- 暂停时 `graph.get_state(config).next` 应是 `('pause_before_tools',)`，`__interrupt__` 里能看到待执行的工具名和参数。
- 恢复后的消息链里，每条 `ToolMessage.tool_call_id` 都能对上 `AIMessage.tool_calls` 的 `id`，否则模型会报 tool_call 不匹配。
- 把用户输入换成不存在的 SKU，`ToolMessage` 的 `status` 变成 `error`，图仍能走到最终回复。
- 反复运行同一份 db：第二次会走"检测到中断的检查点，恢复执行"分支，说明状态真的落在磁盘上。

## 参考

- LangGraph 文档（StateGraph、interrupt / Command、persistence）：https://langchain-ai.github.io/langgraph/
- LangGraph 源码与示例：https://github.com/langchain-ai/langgraph
- `ChatDeepSeek` 集成：https://python.langchain.com/docs/integrations/chat/deepseek/
