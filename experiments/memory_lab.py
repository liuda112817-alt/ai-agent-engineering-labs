import sys
from pathlib import Path
from dotenv import load_dotenv
from typing import Literal, NotRequired, Annotated
from typing_extensions import TypedDict
from dataclasses import dataclass
from langchain_core.messages.utils import (
    trim_messages,
    count_tokens_approximately  
)
from langgraph.store.memory import InMemoryStore
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END, MessagesState
from langchain_deepseek import ChatDeepSeek
from langchain_core.messages import HumanMessage, SystemMessage, RemoveMessage
from langgraph.runtime import Runtime
from langchain_core.tools import tool, InjectedToolArg
from langchain.agents import create_agent
from langgraph.prebuilt import ToolRuntime
from langgraph.store.sqlite import SqliteStore

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

DB_PATH = str(BASE_DIR / "memory_profiles.sqlite")

_model = None
def get_model():
    global _model
    if _model is None:
        _model = ChatDeepSeek(model="deepseek-chat", timeout=30, max_retries=0)
    return _model

def persist_write():
    """入口 1：写入 user-a 的完整资料，打印读回结果后结束。"""
    print(f"[persist-write] 连接 {DB_PATH}")
    with SqliteStore.from_conn_string(DB_PATH) as store:
        store.setup()                                  # 建表（幂等）
        save_profile(store, "user-a",
                     {"training_code": "海棠936", "cabinet": "K-417"})
        print(f"[persist-write] 写入后读回: {read_profile(store, 'user-a')!r}")
    # with 退出 → 连接关闭；数据已落在 sqlite 文件中
    print("[persist-write] 连接已关闭，进程结束")

def persist_read():
    """入口 2：重新连接同一文件，只读 user-a；不初始化、不写入。"""
    print(f"[persist-read] 连接 {DB_PATH}")
    with SqliteStore.from_conn_string(DB_PATH) as store:
        store.setup()                                  # 幂等建表，不碰业务数据
        profile = read_profile(store, "user-a")
        print(f"[persist-read] 读取 user-a: {profile!r}")
    print("[persist-read] 连接已关闭，进程结束")

def agent_update():
    """入口：模型调用 remember_training_code 更新 user-a 的训练代号（写入 SQLite）。"""
    print(f"[agent-update] 连接 {DB_PATH}")
    with SqliteStore.from_conn_string(DB_PATH) as store:
        store.setup()

        # 连接点 1：get_model() 懒加载；连接点 2：create_agent(store=store)
        agent = create_agent(
            model=get_model(),
            tools=[remember_training_code],   # 只暴露更新工具
            store=store,
            context_schema=UserContext,
        )

        print(f"[agent-update] 调用前 user-a = {read_profile(store, 'user-a')!r}")

        # 连接点 3：invoke 也在 with 内 —— 工具执行时连接必须仍打开
        result = agent.invoke(
            {"messages": [("user", "请记住，我的训练代号改为银杉627，其他资料保持不变。")]},
            context=UserContext(user_id="user-a"),
        )

        print("\n[agent-update] 完整消息链")
        for i, m in enumerate(result["messages"]):
            print(f"--- [{i}] type={m.type!r} ---")
            m.pretty_print()

        print(f"\n[agent-update] 调用后 user-a = {read_profile(store, 'user-a')!r}")
    print("[agent-update] 连接已关闭，进程结束")

def agent_read():
    """入口：模型调用 read_my_profile 读取 user-a 的资料（从 SQLite 读取）。"""
    print(f"[agent-read] 连接 {DB_PATH}")
    with SqliteStore.from_conn_string(DB_PATH) as store:
        store.setup()

        agent = create_agent(
            model=get_model(),
            tools=[read_my_profile],          # 只暴露读取工具
            store=store,
            context_schema=UserContext,
        )

        result = agent.invoke(
            {"messages": [("user", "请使用 read_my_profile 查询我已保存的训练代号和资料柜编号。")]},
            context=UserContext(user_id="user-a"),
        )

        print("\n[agent-read] 完整消息链")
        for i, m in enumerate(result["messages"]):
            print(f"--- [{i}] type={m.type!r} ---")
            m.pretty_print()
    print("[agent-read] 连接已关闭，进程结束")

def save_profile(store, user_id, profile):
    """把 profile 字典写入 namespace=("users", user_id)，key="profile"。"""
    store.put(("users", user_id), "profile", profile)

    # namespace = ("users",)
    # key = "profile"
    # print(f"  [save] 传入的 user_id: {user_id!r}")
    # print(f"  [save] 实际使用的 namespace: {namespace!r}")
    # print(f"  [save] 实际使用的 key: {key!r}")
    # store.put(namespace, key, profile)

def read_profile(store, user_id) -> dict | None:
    """读取 profile；不存在返回 None，存在返回其数据字典。"""
    item = store.get(("users", user_id), "profile")
    if item is None:
        return None
    return item.value

    # namespace = ("users",)
    # key = "profile"
    # print(f"  [read] 传入的 user_id: {user_id!r}")
    # print(f"  [read] 实际使用的 namespace: {namespace!r}")
    # print(f"  [read] 实际使用的 key: {key!r}")
    # item = store.get(namespace, key)
    # if item is None:
    #     return None
    # return item.value

def update_profile(store, user_id, changes) -> dict:
    """局部更新：changes 中出现的字段覆盖，未提供的字段保留。
    用户不存在（从未写入）时抛 LookupError；否则写回并返回完整资料。
    """
    existing = read_profile(store, user_id)
    if existing is None:
        raise LookupError(f"user {user_id!r} 不存在，无法更新")
    
    merged = {**existing, **changes}
    save_profile(store, user_id, merged)
    return merged


class State(MessagesState):
    summary: str

@dataclass
class UserContext:
    user_id: str

class UserInfo(TypedDict):
    name: str
    preferred_name: NotRequired[str | None]
    hobby: NotRequired[str | None]
    pet: NotRequired[str | None]

@tool
def save_user_info(user_info: UserInfo, runtime: ToolRuntime[UserContext],) -> str:
    """将用户的个人信息保存到长期记忆中"""
    user_id = runtime.context.user_id
    namespace = ("users", user_id)
    key = "user_info"
    runtime.store.put(namespace, key, dict(user_info))
    print(f"\n[save_user_info] 写入 namespace={namespace!r}, key={key!r}, value={dict(user_info)!r}")
    return "用户信息已成功保存"

@tool
def remember_training_code(training_code: str, runtime: ToolRuntime[UserContext],) -> str:
    """用户明确要求记住或更正训练代号时，更新当前用户的训练代号。"""
    user_id = runtime.context.user_id
    store = runtime.store

    updated = update_profile(store, user_id, {"training_code": training_code})

    print(f"\n[remember_training_code] user_id={user_id!r}")
    print(f"[remember_training_code] 写回完整资料: {updated!r}")

    return f"已更新训练代号。当前完整资料：{updated}"

@tool
def read_my_profile(runtime: ToolRuntime[UserContext]) -> str:
    """读取当前用户已保存的训练代号和资料柜编号。"""
    user_id = runtime.context.user_id
    store = runtime.store

    profile = read_profile(store, user_id)
    print(f"\n[read_my_profile] user_id={user_id!r}, profile={profile!r}")

    if profile is None:
        return f"未找到用户 {user_id!r} 已保存的资料。"
    return (
        f"训练代号：{profile.get('training_code')}；"
        f"资料柜编号：{profile.get('cabinet')}"
    )

def check_thread_owner(store, user_id, thread_id):
    """进入图之前检查会话归属。
    未登记 -> 绑定当前用户；已登记且相同 -> 放行；不同 -> PermissionError（保留原归属）。
    """
    ns = ("thread_owners",)
    rec = store.get(ns, thread_id)

    if rec is None:
        store.put(ns, thread_id, {"user_id": user_id})
        print(f"[check_thread_owner] 会话 {thread_id!r} 未登记，绑定到 {user_id!r}")
        return
    
    owner = rec.value.get("user_id")
    if owner != user_id:
        raise PermissionError(
            f"会话 {thread_id!r} 已归属 {owner!r}，拒绝 {user_id!r} 访问"
        )
    print(f"[check_thread_owner] 会话 {thread_id!r} 已归属 {owner!r}，放行 {user_id!r}")


def call_model(state: MessagesState, runtime: Runtime[UserContext]):
    # 三路参数各取所需：thread_id 已由框架用来加载 state；这里取 context 与 store
    user_id = runtime.context.user_id
    profile = read_profile(runtime.store, user_id)

    print(f"\n[call_model] user_id={user_id!r}")
    print(f"[call_model] 节点收到的原始消息数量: {len(state['messages'])}")
    for i, m in enumerate(state["messages"]):
        print(f"    [{i}] type={m.type!r}, content={m.content!r}")
    print(f"[call_model] 从 Store 读取的 profile: {profile!r}")

    messages = []
    if profile:
        messages.append(SystemMessage(content=(
            f"用户资料（来自长期记忆）：训练代号={profile.get('training_code')!r}，"
            f"资料柜编号={profile.get('cabinet')!r}"
        )))
    messages.extend(state["messages"])

    print(f"[call_model] 实际发给模型的消息数量: {len(messages)}")
    for i, m in enumerate(messages):
        print(f"    [input {i}] type={m.type!r}, content={m.content!r}")

    response = _model.invoke(messages)
    return {"messages": [response]}

store = InMemoryStore()
save_profile(store, "user-a", {"training_code": "青松731", "cabinet": "K-417"})
save_profile(store, "user-b", {"training_code": "白鹭205", "cabinet": "L-302"})

checkpointer = InMemorySaver()
builder = StateGraph(MessagesState, context_schema=UserContext) # 声明 context 类型
builder.add_node("call_model", call_model)
builder.add_edge(START, "call_model")
builder.add_edge("call_model", END)
graph = builder.compile(checkpointer=checkpointer, store=store) # 编译时接入共享 Store

def thread_msg_ids(thread_id):
    st = graph.get_state({"configurable": {"thread_id": thread_id}})
    if not st.values:
        return []
    return [m.id for m in st.values.get("messages", [])]

def thread_owner(thread_id):
    rec = store.get(("thread_owners",), thread_id)
    return rec.value if rec else None

def run(turn_label, thread_id, user_id, prompt, catch_permission=False):
    print(f"\n========== {turn_label} ==========")
    print(f"thread_id={thread_id!r}, user_id={user_id!r}")

    try:
        check_thread_owner(store, user_id, thread_id)   # ← 在 graph.invoke 之前
    except PermissionError as e:
        if catch_permission:
            print(f"[拒绝] {e}")
            return None
        raise

    result = graph.invoke(
        {"messages": [("user", prompt)]},
        {"configurable": {"thread_id": thread_id}},   # 会话维度
        context=UserContext(user_id=user_id),          # 用户维度（经 runtime.context 注入）
    )
    print(f"[最终回答] {result['messages'][-1].content!r}")

# run("第1次 / session-1", "session-1", "user-a",
#     "本次会话的练习暗号是柠檬594。请只回复：收到。")

# run("第2次 / session-2（全新会话）", "session-2", "user-a",
#     "我的训练代号、资料柜编号和上个会话的练习暗号分别是什么？不知道请说明。")

# run("第3次 / session-1（回到原会话）", "session-1", "user-a",
#     "本次会话的练习暗号是什么？")

# ids_before = thread_msg_ids("session-1")
# owner_before = thread_owner("session-1")
# run("第4次 / user-b 使用 user-a 的 session-1", "session-1", "user-b",
#     "本次会话的练习暗号是什么？不知道请说明。", catch_permission=True)
# ids_after = thread_msg_ids("session-1")
# owner_after = thread_owner("session-1")

# print(f"\n[验收] session-1 消息 ID 列表是否相同: {ids_before == ids_after}")
# print(f"[验收]   before={ids_before}")
# print(f"[验收]   after ={ids_after}")
# print(f"[验收] session-1 归属: before={owner_before!r}, after={owner_after!r}")
# print(f"[验收] 归属仍为 user-a: {owner_after == {'user_id': 'user-a'}}")

# run("第5次 / user-b 的独立会话 session-b-1", "session-b-1", "user-b",
#     "本次会话的练习暗号是什么？不知道请说明。")

if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else None

    if arg == "persist-write":
        persist_write()
    elif arg == "persist-read":
        persist_read()
    elif arg == "agent-update":
        agent_update()
    elif arg == "agent-read":
        agent_read()
    elif arg is None:
        print("[提示] 未传参数，执行同进程先写后读；"
              "跨进程请用 persist-write / persist-read / agent-update / agent-read")
    else:
        print("usage: python memory_lab.py "
              "[persist-write|persist-read|agent-update|agent-read]")
        sys.exit(1)

    # if len(sys.argv) < 2 or sys.argv[1] not in ("persist-write", "persist-read"):
    #     print("usage: python memory_lab.py [persist-write|persist-read]")
    #     sys.exit(1)

    # if sys.argv[1] == "persist-write":
    #     persist_write()
    # else:
    #     persist_read()

# def demo_remember_training_code():
#     print("\n========== 演示：工具更新 + 工具读取 ==========")

#     # 与资料函数共用 key="profile"；姓名演示的 "user_info" 是另一条记录，互不干扰
#     store = InMemoryStore()
#     save_profile(store, "user-a", {"training_code": "青松731", "cabinet": "K-417"})
#     save_profile(store, "user-b", {"training_code": "白鹭205", "cabinet": "L-302"})
#     print(f"[初始化] user-a = {read_profile(store, 'user-a')!r}")
#     print(f"[初始化] user-b = {read_profile(store, 'user-b')!r}")

#     agent = create_agent(
#         model=model,
#         tools=[remember_training_code, read_my_profile],    # 只放这个工具，聚焦本轮验证
#         store=store,                       # 工具通过 ToolRuntime.store 拿到它
#         context_schema=UserContext,
#     )

#     def dump_tool_calls(result):
#         print("\n[工具请求]")
#         for m in result["messages"]:
#             for tc in (getattr(m, "tool_calls", None) or []):
#                 print(f"    name={tc['name']!r}, args={tc['args']!r}")

#     print("\n---------- 第 1 次 invoke：更新 ----------")
#     result1 = agent.invoke(
#         {"messages": [("user", "请记住，我的训练代号改为海棠936，其他资料保持不变。")]},
#         context=UserContext(user_id="user-a"),
#     )
#     dump_tool_calls(result1)

#     print("\n[第1次 完整消息链]")
#     for i, m in enumerate(result1["messages"]):
#         print(f"--- [{i}] type={m.type!r} ---")
#         m.pretty_print()
    
#     print("\n---------- 第 2 次 invoke：读取 ----------")
#     result2 = agent.invoke(
#         {"messages": [("user", "请使用 read_my_profile 查询我已保存的训练代号和资料柜编号。")]},
#         context=UserContext(user_id="user-a"),
#     )
#     dump_tool_calls(result2)
#     print("\n[第2次 完整消息链]")
#     for i, m in enumerate(result2["messages"]):
#         print(f"--- [{i}] type={m.type!r} ---")
#         m.pretty_print()

#     # 执行后读回两个用户，检查隔离与字段保留
#     print("\n[执行后资料]")
#     print(f"user-a = {read_profile(store, 'user-a')!r}")
#     print(f"user-b = {read_profile(store, 'user-b')!r}")


# demo_remember_training_code()

# def demo_memory_write():
#     print("\n========== 演示内存写入 ==========")
#     store = InMemoryStore()

#     # 3. create_agent 把 model + tools + store + context_schema 连起来
#     agent = create_agent(
#         model=model,                     # 你的 ChatDeepSeek
#         tools=[save_user_info],
#         store=store,                     # 工具通过 runtime.store 拿到它
#         context_schema=UserContext,      # 工具通过 runtime.context 拿到 user_id
#     )

#     # 4. 一次 invoke 触发模型→工具→模型
#     result = agent.invoke(
#         {"messages": [("user", "请记住，我的名字是刘一凡。")]},
#         context=UserContext(user_id="user-a"),
#     )

#     print("\n[完整消息链]")
#     for i, m in enumerate(result["messages"]):
#         print(f"--- [{i}] type={m.type!r} ---")
#         m.pretty_print()

#     # 最后读回写入的记录
#     item = store.get(("users", "user-a"), "user_info")
#     print(f"\n[读回记录] {item.value if item else None}")


# demo_memory_write()

# print("========== 1. 初始化 user-a / user-b ==========")
# store = InMemoryStore()
# save_profile(store, "user-a", {"training_code": "old-a", "cabinet": "K-417"})
# save_profile(store, "user-b", {"training_code": "old-b", "cabinet": "L-302"})
# print(f"[user-a] {read_profile(store, 'user-a')!r}")
# print(f"[user-b] {read_profile(store, 'user-b')!r}")

# print("\n========== 2. 仅更新 user-a 的训练代号 ==========")
# returned = update_profile(store, "user-a", {"training_code": "青松731"})
# print(f"[update 返回值] {returned!r}")
# print(f"[user-a 更新后] {read_profile(store, 'user-a')!r}")

# print("\n========== 3. 确认 user-b 未受影响 ==========")
# print(f"[user-b 更新后] {read_profile(store, 'user-b')!r}")

# print("\n========== 4. 更新不存在的 user-c ==========")
# try:
#     update_profile(store, "user-c", {"training_code": "x"})
# except LookupError as e:
#     print(f"[捕获 LookupError] {e}")
# print(f"[user-c 读取] {read_profile(store, 'user-c')!r}")

# def reject(state: MessagesState):
#     # 直接抛出，不返回任何值
#     raise PermissionError("节点内拒绝")


# # 1. 独立测试图：START → reject → END
# test_builder = StateGraph(MessagesState)
# test_builder.add_node("reject", reject)
# test_builder.add_edge(START, "reject")
# test_builder.add_edge("reject", END)

# # 2. 新的 InMemorySaver（与主实验的 checkpointer 完全隔离）
# test_checkpointer = InMemorySaver()
# test_graph = test_builder.compile(checkpointer=test_checkpointer)

# # 3. 新的 thread_id
# test_config = {"configurable": {"thread_id": "reject-test-1"}}

# # 4. 用一条用户消息调用图
# try:
#     test_graph.invoke(
#         {"messages": [("user", "这是一条应该被拒绝的测试输入。")]},
#         test_config,
#     )
# except PermissionError as e:
#     print(f"[捕获异常] {e}")

# # 5. 用测试图的 get_state 检查最新状态
# snap = test_graph.get_state(test_config)
# msgs = snap.values.get("messages", []) if snap.values else []

# print(f"\n[test_graph.get_state] 消息数量: {len(msgs)}")
# for i, m in enumerate(msgs):
#     print(f"    [{i}] type={m.type!r}, id={m.id!r}, content={m.content!r}")
# print(f"[test_graph.get_state] next（待执行节点）: {snap.next}")

# def call_model(state: State):
#     # messages = trim_messages(
#     #     state["messages"],
#     #     strategy="last", # 优先保留靠后的消息
#     #     token_counter=count_tokens_approximately, # 按近似 token 数控制预算，不是保留128条消息
#     #     max_tokens=128,
#     #     start_on="human", # 裁剪结果从用户消息开始
#     #     end_on=("human", "tool"), # 结果以用户或工具消息结束
#     # )

#     summary = state.get("summary", "")

#     if summary:
#         system_message = f"之前对话的摘要: {summary}"
#         messages = [SystemMessage(content=system_message)] + state["messages"]
#     else:
#         messages = state["messages"]
    
#     print(f"\n[call_model] 实际发送给模型的消息数量: {len(messages)}")
#     for i, m in enumerate(messages):
#         print(f"    [{i}] type={m.type!r}, content={m.content!r}")

#     # messages = state["messages"]
#     # print(f"\n[call_model] 发送给模型的消息数量: {len(messages)}")

#     # print(f"\n[call_model] 状态中保存的消息数量: {len(state['messages'])}")
#     # print(f"[call_model] 裁剪后准备发送的消息数量: {len(messages)}")
#     # print("[call_model] 准备发送的每条消息：")
#     # for i, msg in enumerate(messages):
#     #     print(f"    [{i}] type={msg.type!r}, content={msg.content!r}")

#     response = model.invoke(messages)
#     return {"messages": [response]}

# # 条件路由：超过 6 条 → summarize，否则 END
# def should_continue(state: State) -> Literal["summarize_conversation", "__end__"]:
#     messages = state["messages"]
#     if len(messages) > 6:
#         return "summarize_conversation"
#     return END

# # 摘要节点：生成/更新摘要 + 删除除最后 2 条外的所有消息
# def summarize_conversation(state: State):
#     summary = state.get("summary", "")

#     if summary:
#         summary_message = (
#             f"这是迄今为止对话的总结: {summary}\n\n"
#              "根据上述新消息更新摘要。请遵循以下规则："
#                 "1. 输出完整的更新摘要（不是差异，也不是更新日志）。\n"
#                 "2. 保留旧摘要中仍然有效的每一个事实。"
#                 "3. 当用户明确更正某个事实时，用更正后的值替换旧值；"
#                 "用户未更正的事实必须保持不变。"
#                 "仅返回已更新的摘要文本。"
#         )
#     else:
#         summary_message = (
#             "对上述对话进行总结:"
#             "捕捉用户所述的所有具体事实（标识符、代码、偏好等）。"
#             "并注意对之前事实的任何明确更正。"
#             "仅返回摘要文本。"
#         )
    
#     messages = state["messages"] + [HumanMessage(content=summary_message)]
#     response = model.invoke(messages)

#     delete_messages = [RemoveMessage(id=m.id) for m in state["messages"][:-2]]

#     print(f"\n[summarize_conversation] 收到消息数: {len(state['messages'])}（保留最后 2 条）")
#     print(f"[summarize_conversation] 新摘要: {response.content!r}")
#     print(f"[summarize_conversation] 返回删除标记数量: {len(delete_messages)}")

#     return {"summary": response.content, "messages": delete_messages}



# # def compact_history(state: MessagesState):
# #     messages = state["messages"]
# #     print(f"\n[compact_history] 收到的消息数量: {len(messages)}")

# #     keep = 4
# #     if len(messages) <= keep:
# #         print(f"[compact_history] 未超过保留阈值({keep})，返回删除标记数量: 0")
# #         return {}
    
# #     to_remove = messages[:-keep]
# #     remove_msgs = [RemoveMessage(id=m.id) for m in to_remove]
# #     print(f"[compact_history] 返回删除标记数量: {len(remove_msgs)}（保留最后 {keep} 条）")
# #     return {"messages": remove_msgs}


# checkpointer = InMemorySaver()
# builder = StateGraph(State)
# builder.add_node("conversation", call_model)
# builder.add_node("summarize_conversation", summarize_conversation)
# builder.add_edge(START, "conversation")
# builder.add_conditional_edges("conversation", should_continue)
# builder.add_edge("summarize_conversation", END)
# graph = builder.compile(checkpointer=checkpointer)

# config = {"configurable": {"thread_id": "summary-exp-482"}}

# turns = [
#     "我的训练代号是松柏482，我的资料柜编号是K-417。请只回复：收到。",
#     "这轮只回复：继续。",
#     "这轮只回复：准备好了。",
#     "这轮只回复：开始吧。",
#     "这轮只回复：明白。",
#     "更正一下，我的训练代号现在是青松731，资料柜编号保持不变。请只回复：收到。",
#     "这轮只回复：继续。",
#     "我的当前训练代号和资料柜编号分别是什么？不知道请说明。",
# ]

# # for i, prompt in enumerate(turns, 1):
# #     print(f"\n========== 第 {i} 轮 ==========")
# #     result = graph.invoke({"messages": [("user", prompt)]}, config)

# #     msgs = result["messages"]
# #     summary = result.get("summary", "")
# #     print(f"[第{i}轮结束后] 消息数量: {len(msgs)}，摘要是否非空: {bool(summary)}")
# #     if summary:
# #         print(f"[第{i}轮结束后] 当前摘要内容: {summary!r}")
# #     print(f"[第{i}轮结束后] 最终 AI 回复: {msgs[-1].content!r}")

# print("========== 1. 保存并读取 user-a ==========")
# store = InMemoryStore()

# save_profile(store, "user-a", {"training_code": "青松731", "cabinet": "K-417"})
# save_profile(store, "user-a", {"training_code": "白鹭205", "cabinet": "L-302"})
# profile_a = read_profile(store, "user-a")
# print(f"[user-a] 读取结果: {profile_a!r}")

# print("\n========== 2. 读取尚未写入的 user-b ==========")
# profile_b = read_profile(store, "user-b")
# print(f"[user-b] 读取结果: {profile_b!r}")

# print("\n========== 3. 保存 user-b 后，分别读取 user-a / user-b ==========")
# save_profile(store, "user-b", {"training_code": "白鹭205", "cabinet": "L-302"})

# profile_a = read_profile(store, "user-a")
# profile_b = read_profile(store, "user-b")
# print(f"[user-a] 读取结果: {profile_a!r}")
# print(f"[user-b] 读取结果: {profile_b!r}")
# print(f"两者是否独立: {profile_a != profile_b}")

# print("\n========== 4. 新建 InMemoryStore，读取 user-a ==========")
# store2 = InMemoryStore()
# profile_a_in_store2 = read_profile(store2, "user-a")
# print(f"[新 Store 中的 user-a] 读取结果: {profile_a_in_store2!r}")



# config = {"configurable": {"thread_id": "1"}}
# graph.invoke({"messages": "hi, my name is bob"}, config)
# graph.invoke({"messages": "write a short poem about cats"}, config)
# graph.invoke({"messages": "now do the same but for dogs"}, config)
# final_response = graph.invoke({"messages": "what's my name?"}, config)

# final_response["messages"][-1].pretty_print()

# history = final_response["messages"][:-1]
# print("\n===== 末尾 n 条消息诊断 =====")
# for n in (1, 2, 3):
#     tail = history[-n:]
#     roles = " → ".join(m.type for m in tail)
#     print(f"末尾{n}条: 角色序列=[{roles}], 估算 token 数={count_tokens_approximately(tail)}")

# print("\n===== 裁剪预算对比 =====")
# original_tokens = count_tokens_approximately(history)

# for budget in (128, 512, original_tokens):
#     trimmed = trim_messages(
#         history,
#         strategy="last",
#         token_counter=count_tokens_approximately,
#         max_tokens=budget,
#         start_on="human",
#         end_on=("human", "tool"),
#     )
#     trimmed_tokens = count_tokens_approximately(trimmed)

#     first_human = next((m for m in history if m.type == "human"), None)
#     keeps_intro = any(
#         m.type == "human"
#         and first_human is not None
#         and m.content == first_human.content
#         for m in trimmed
#     )

#     print(f"裁剪预算: {budget}")
#     print(f"  原历史的估算 token 数: {original_tokens}")
#     print(f"  裁剪后的估算 token 数: {trimmed_tokens}")
#     print(f"  裁剪后的消息数量: {len(trimmed)}")
#     print(f"  是否保留最早的自我介绍: {keeps_intro}")

# # ===== 确认图状态中的原历史未被改动 =====
# state_msgs = graph.get_state(config).values["messages"]
# print(f"\n图状态中的消息数量: {len(state_msgs)}（对比用 history 长度: {len(history)}）")