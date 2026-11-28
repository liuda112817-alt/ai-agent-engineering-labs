# 01 · Tool Calling

## 实现什么

`tool_executor.py` 是一版不依赖框架的工具调用骨架，重点是**把工具执行这一步做稳**：

- **声明与注册分离**：`tools` 列表只放 JSON Schema 给模型看，`tool_registry` 才是真正的函数入口；模型永远拿不到函数对象。
- **参数双重把关**：先 `json.loads` 捕获 `json_decode_error`，再在函数内部做类型检查（`sku` 必须是 `str`），错误一路以 `{"ok": false, "error": ...}` 回填，模型能看到原因，而不是调用方崩掉。
- **线程池 + 超时**：`execute_tool_call_with_timeout` 用 `future.result(timeout=1)` 等待，超时立刻返回 `tool_timeout`，慢工具不会拖住整个循环。
- **同参复用**：以 `(工具名, sort_keys 后的参数)` 作为缓存键，同一个 `run_agent` 内重复的参数直接复用已有 future，避免重复查询。
- **Agent 循环**：请求模型 → 追加 `response.output` → 收集 `function_call` → 执行并回填 `function_call_output` → 直到模型不再请求工具；循环用 `max_turns` 兜底，超限抛 `RuntimeError`。

## 依赖

```bash
pip install -r requirements.txt
```

## 运行

```bash
python tool_executor.py
```

脚本会跑两次：第一次完整流程（`max_turns=4`），第二次故意只给 `max_turns=1` 来撞上限。

## 验证

- `get_stock("SKU-001")` 被刻意 `sleep(2)`，而超时设成 1 秒 → 日志里应出现 `tool_timeout`，且总耗时远小于 2 秒，说明超时没阻塞主循环。
- 连续两次相同参数时，日志先出现"提交新任务"，再出现"复用相同参数的查询"。
- 第二次运行时模型还在请求工具，应抛出"达到最大请求次数上限"的 `RuntimeError`，说明循环有硬边界而不是死循环。
- 查不存在的 SKU 时返回 `{"ok": false, "error": "tool_execution_error", "message": "SKU-XXX商品不存在"}`。

## 参考

- OpenAI Function Calling（`tools` / `function_call` / `function_call_output` 的结构）：https://platform.openai.com/docs/guides/function-calling
- DeepSeek 兼容 OpenAI SDK 的调用方式：https://api-docs.deepseek.com/
- `concurrent.futures` 的 Future 超时语义：https://docs.python.org/3/library/concurrent.futures.html
