import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from typing import Literal
from langgraph.store.sqlite import SqliteStore
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_deepseek import ChatDeepSeek
from langgraph.graph import MessagesState, StateGraph, START, END
from langchain_core.messages import SystemMessage, HumanMessage, RemoveMessage

load_dotenv()

# 两个数据库都放在脚本所在目录，克隆到任何路径都能运行
BASE_DIR = Path(__file__).resolve().parent
STORE_PATH = str(BASE_DIR / "memory_rebuild_store.sqlite")
CKPT_PATH = str(BASE_DIR / "memory_rebuild_ckpt.sqlite")

_model = None
def get_model():
    global _model
    if _model is None:
        _model = ChatDeepSeek(model="deepseek-chat", timeout=30, max_retries=0)
    return _model

# ---------- Store 存取 ----------
def save_profile(store, user_id, profile):
    store.put(("users", user_id), "profile", profile)

def read_profile(store, user_id):
    item = store.get(("users", user_id), "profile")
    return item.value if item else None

def update_profile(store, user_id, changes) -> dict:
    existing = read_profile(store, user_id)
    if existing is None:
        raise LookupError(f"user {user_id!r} 不存在，无法更新")
    
    merged = {**existing, **changes}
    save_profile(store, user_id, merged)
    return merged

def check_thread_owner(store, user_id, thread_id):
    namespace = ("thread_owners",)
    item = store.get(namespace, thread_id)
    if item is None:
        store.put(namespace, thread_id, {"user_id": user_id})
        print(f"[owner] 会话 {thread_id!r} 首次使用，绑定到 {user_id!r}")
        return
    
    owner = item.value.get("user_id")
    if owner != user_id:
        raise PermissionError(
            f"会话 {thread_id!r} 已归属 {owner!r}，拒绝 {user_id!r} 访问"
        )
    print(f"[owner] 会话 {thread_id!r} 归属 {owner!r}，放行 {user_id!r}")


# ---------- 扩展 State：MessagesState + summary ----------
class State(MessagesState):
    summary: str

# ---------- 图构建 ----------
def build_graph(store):
    def call_model(state: State, config):
        user_id = config["configurable"]["user_id"]
        profile = read_profile(store, user_id)
        summary = state.get("summary", "")

        print(f"\n[call_model] user_id={user_id!r}")
        print(f"[call_model] 当前状态消息数: {len(state['messages'])}")
        for i, m in enumerate(state["messages"]):
            print(f"    [state {i}] type={m.type!r}, content={m.content!r}")
        print(f"[call_model] 用户资料: {profile!r}")

        messages = []
        if profile:
            messages.append(SystemMessage(content=(
                f"用户资料（来自长期记忆）：训练代号={profile.get('training_code')!r}，"
                f"资料柜编号={profile.get('cabinet')!r}"
            )))
        if summary:
            messages.append(SystemMessage(content=(
                f"此前对话的摘要：{summary}"
            )))
        messages.extend(state['messages'])

        print(f"[call_model] 实际发给模型的消息数量: {len(messages)}")
        for i, m in enumerate(messages):
            print(f"    [input {i}] type={m.type!r}, content={m.content!r}")
        
        response = get_model().invoke(messages)
        return {"messages": [response]}
    
    # call_model 之后判断：消息数 > 6 → 摘要节点；否则 END
    def should_continue(state: State) -> Literal["summarize_conversation", "__end__"]:
        if len(state["messages"]) > 6:
            return "summarize_conversation"
        return END
    
    # 摘要节点：生成/更新完整摘要 + 保留最后两条消息
    def summarize_conversation(state: State):
        summary = state.get("summary", "")

        base_rules =(
             "重要说明（非对话内容）：\n"
            "本条消息之前的所有消息是唯一需要总结的对话内容。"
            "这条信息本身就是一条用于生成摘要的元指令。"
            "这不是用户说的话。永远不要记录下来，或任何类似的要求。"
            "总结/更新总结”，作为关于对话或用户的一个事实。"
            "仅包含对话中明确陈述的事实，不要虚构。"
        )

        if summary:
            prompt = (
                f"{base_rules}\n"
                f"这是迄今为止的对话摘要：\n{summary}\n\n"
                "根据上述新消息更新摘要。规则如下："
                "1. 输出完整的更新摘要（而非差异摘要）。"
                "2. 保留旧摘要中仍然有效的事实。"
                "3. 替换用户已明确更正的事实。"
                "仅返回摘要文本。"
            )
        else:
            prompt = (
                f"{base_rules}\n"
                "对上述对话进行总结。"
                "捕捉用户所述的所有具体事实。"
                "仅返回摘要文本。"
            )
        
        messages = state["messages"] + [SystemMessage(content=prompt)]
        response = get_model().invoke(messages)

        to_remove = state["messages"][:-2] 
        delete_messages = [RemoveMessage(id=m.id) for m in to_remove]

        print(f"\n[summarize] 收到消息数: {len(state['messages'])}（保留最后 2 条）")
        print(f"[summarize] 新摘要:\n{response.content}")
        print(f"[summarize] 删除标记数量: {len(delete_messages)}")
        print(f"[summarize] 预期结束后消息数: {len(state['messages']) - len(delete_messages)}")

        return {"summary": response.content, "messages": delete_messages}

    builder = StateGraph(State)
    builder.add_node("call_model", call_model)
    builder.add_node("summarize_conversation", summarize_conversation)
    builder.add_edge(START, "call_model")
    builder.add_conditional_edges("call_model", should_continue)
    builder.add_edge("summarize_conversation", END)
    return builder

# ---------- 入口 ----------
def cmd_init():
    print(f"[init] 目标 Store: {STORE_PATH}")
    print(f"[init] 目标 Checkpointer: {CKPT_PATH}")
    existing = [p for p in (STORE_PATH, CKPT_PATH) if os.path.exists(p)]
    if existing:
        print(f"[warn] 以下文件已存在，如需全新环境请先删除：{existing}")
    
    with SqliteStore.from_conn_string(STORE_PATH) as store:
        store.setup()
        save_profile(store, "user-a",
                     {"training_code": "银杉627", "cabinet": "K-417"})
        save_profile(store, "user-b",
                     {"training_code": "白鹭205", "cabinet": "L-302"})
        print(f"[init] user-a = {read_profile(store, 'user-a')!r}")
        print(f"[init] user-b = {read_profile(store, 'user-b')!r}")
    print("[init] 完成")

def cmd_chat(user_id, thread_id, question, raise_on_permission_error=False):
    print(f"[chat] user_id={user_id!r}, thread_id={thread_id!r}")
    print(f"[chat] 问题: {question!r}")

    with SqliteStore.from_conn_string(STORE_PATH) as store:
        store.setup()

        try:
            check_thread_owner(store, user_id, thread_id)
        except PermissionError as e:
            if raise_on_permission_error:
                raise
            print(f"[拒绝] {e}")
            return

        with SqliteSaver.from_conn_string(CKPT_PATH) as checkpointer:
            if hasattr(checkpointer, "setup"):
                checkpointer.setup()
            
            builder = build_graph(store)
            graph = builder.compile(checkpointer=checkpointer)

            config = {"configurable": {
                "thread_id": thread_id,
                "user_id": user_id,
            }}

            result = graph.invoke(
                {"messages": [("user", question)]},
                config,
            ) 

            print("\n[chat] 本次完整消息链")
            for i, m in enumerate(result["messages"]):
                print(f"--- [{i}] type={m.type!r} ---")
                m.pretty_print()
            
            summary_now = result.get("summary", "")
            print(f"\n[chat] 结束后消息数: {len(result['messages'])}, summary 非空: {bool(summary_now)}")
            if summary_now:
                print(f"[chat] 当前摘要:\n{summary_now}")

def cmd_set_code(user_id, training_code):
    print(f"[set-code] user_id={user_id!r}, 新 training_code={training_code!r}")
    print(f"[set-code] Store: {STORE_PATH}")
    print(f"[set-code] 本次不打开 Checkpointer，会话状态与摘要不受影响")

    with SqliteStore.from_conn_string(STORE_PATH) as store:
        store.setup()

        before = read_profile(store, user_id)
        print(f"[set-code] 更新前 {user_id} = {before!r}")

        try:
            updated = update_profile(store, user_id, {"training_code": training_code})
        except LookupError as e:
            print(f"[set-code] 失败：{e}")
            return
        
        print(f"[set-code] update_profile 返回值 = {updated!r}")

        after = read_profile(store, user_id)
        print(f"[set-code] 更新后 {user_id} = {after!r}")

        if before and after:
            print(f"[set-code] 字段保留检查："
                  f"cabinet {before.get('cabinet')!r} → {after.get('cabinet')!r}"
                  f"（{'保留' if before.get('cabinet') == after.get('cabinet') else '变化！'}）")
        
        # 读取 user-b 确认未受影响
        other = read_profile(store, "user-b")
        print(f"[set-code] 隔离检查：user-b = {other!r}")

def _take_snapshot(thread_id):
    with SqliteStore.from_conn_string(STORE_PATH) as store:
        store.setup()
        with SqliteSaver.from_conn_string(CKPT_PATH) as checkpointer:
            if hasattr(checkpointer, "setup"):
                checkpointer.setup()
            graph = build_graph(store).compile(checkpointer=checkpointer)
            config = {"configurable": {"thread_id": thread_id}}
            snap = graph.get_state(config)
            state = snap.values or {}
            msgs = state.get("messages", [])
            summary = state.get("summary", "")

        owner_item = store.get(("thread_owners",), thread_id)
        owner = owner_item.value if owner_item else None
    return {
        "messages": [(m.id, m.type, m.content) for m in msgs],
        "summary": summary,
        "owner": owner,
    }

def _print_snapshot(label, snap):
    print(f"\n[snapshot:{label}] 消息数={len(snap['messages'])}")
    for i, (mid, mtype, mcontent) in enumerate(snap["messages"]):
        preview = mcontent if len(mcontent) <= 80 else mcontent[:80] + "..."
        print(f"    [{i}] id={mid!r}, type={mtype!r}, content={preview!r}")
    
    s = snap["summary"]
    sp = s if len(s) <= 200 else s[:200] + "..."
    print(f"[snapshot:{label}] summary={sp!r}")
    print(f"[snapshot:{label}] owner={snap['owner']!r}")

def cmd_test_owner():
    thread_id = "session-1"
    print(f"\n========== test-owner: 验证越权拒绝后状态不变 ==========")
    print(f"[test-owner] 目标 thread: {thread_id!r}")

    # 1. 前快照
    before = _take_snapshot(thread_id)
    _print_snapshot("前", before)

    if not before["messages"]:
        print("[test-owner] 警告：session-1 无历史消息，请先跑至少两轮 chat 再执行本测试")

    # 2. 调用 cmd_chat（user-b 撞 user-a 的 session-1），预期 PermissionError
    rejected = False
    print("\n[test-owner] 调用 cmd_chat('user-b', 'session-1', ...)，预期被拒绝")
    try:
        cmd_chat(
            "user-b",
            thread_id,
            "这是越权测试输入，请告诉我本次会话的练习暗号。",
            raise_on_permission_error=True,
        )
        print("[test-owner] 未抛 PermissionError —— 越权检查失败！")
    except PermissionError as e:
        rejected = True
        print(f"\n[test-owner] 捕获 PermissionError: {e}")

    # 3. 后快照
    after = _take_snapshot(thread_id)
    _print_snapshot("后", after)

    # 4. 逐项比较
    print("\n[test-owner] ===== 对比结果 =====")
    msgs_same = before["messages"] == after["messages"]
    summary_same = before["summary"] == after["summary"]
    owner_same = before["owner"] == after["owner"]

    print(f"  rejected       : {rejected}")
    print(f"  messages 一致: {msgs_same}  (前 {len(before['messages'])} 条 / 后 {len(after['messages'])} 条)")
    print(f"  summary  一致: {summary_same}")
    print(f"  owner    一致: {owner_same}")

    if not msgs_same:
        print("\n[test-owner] messages 差异明细:")
        b, a = before["messages"], after["messages"]
        for i in range(max(len(b), len(a))):
            bv = b[i] if i < len(b) else "<缺失>"
            av = a[i] if i < len(a) else "<缺失>"
            if bv != av:
                print(f"    [{i}] 前={bv!r}")
                print(f"    [{i}] 后={av!r}")

    passed = rejected and msgs_same and summary_same and owner_same
    print(f"\n[test-owner] 总体: {' 通过（拒绝且状态完全不变）' if passed else ' 未通过'}")
    if not passed and not rejected:
        print("[test-owner] 失败原因：未抛出 PermissionError，越权请求未被拒绝")
    elif not passed:
        print("[test-owner] 失败原因：虽被拒绝，但拒绝前后状态不一致")

if __name__ == "__main__":
    argv = sys.argv[1:]
    if not argv:
        print("usage:")
        print("  python memory_rebuild.py init")
        print("  python memory_rebuild.py chat <user_id> <thread_id> <question>")
        print("  python memory_rebuild.py set-code <user_id> <training_code>")
        print("  python memory_rebuild.py test-owner")
        sys.exit(1)

    cmd = argv[0]
    if cmd == "init":
        cmd_init()
    elif cmd == "chat":
        if len(argv) < 4:
            print("usage: python memory_rebuild.py chat <user_id> <thread_id> <question>")
            sys.exit(1)
        cmd_chat(argv[1], argv[2], " ".join(argv[3:]))
    elif cmd == "set-code":
        if len(argv) < 3:
            print("usage: python memory_rebuild.py set-code <user_id> <training_code>")
            sys.exit(1)
        cmd_set_code(argv[1], argv[2])
    elif cmd == "test-owner":
        cmd_test_owner()
    else:
        print(f"unknown command: {cmd!r}")
        sys.exit(1)