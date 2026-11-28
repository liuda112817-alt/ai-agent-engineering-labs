import time
import json
from pathlib import Path
from typing import Literal
from typing_extensions import TypedDict, Annotated
from langgraph.errors import GraphRecursionError
from langgraph.graph import StateGraph, MessagesState, START, END
from langchain_core.messages import HumanMessage, AIMessage
from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek
from langgraph.prebuilt import ToolNode
from langchain_core.messages import ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import interrupt, Command

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

llm = ChatDeepSeek(
    model="deepseek-flash",
    timeout=30,
    max_retries=0,
)

def multiply(a: int, b: int) -> int:
    """计算两个整数的乘积。"""
    print("=== 本地 multiply 执行 ===")
    return a * b
    # raise RuntimeError("模拟乘法服务故障")

llm_with_tools = llm.bind_tools([multiply])
# print("=== 发送给模型的工具声明 ===")
# print(llm_with_tools.kwargs["tools"])

def reply(state: MessagesState):
    print("--- reply 节点收到的消息 ---")
    for msg in state["messages"]:
        print(f"类型: {type(msg).__name__}, ID: {msg.id}, Content: {msg.content}")
    
        if isinstance(msg, ToolMessage):
            print(f"  -> [ToolMessage 详情] status: {getattr(msg, 'status', 'N/A')}")
            print(f"  -> [ToolMessage 详情] content: {msg.content}")
            print(f"  -> [ToolMessage 详情] tool_call_id: {msg.tool_call_id}")
    
    print("\n--- 正在调用 DeepSeek 模型... ---")
    ai_response = llm_with_tools.invoke(state["messages"])

    print(f"\n--- 模型返回对象信息 ---")
    print(f"类型: {type(ai_response).__name__}")
    print(f"ID: {ai_response.id}")
    print(f"内容: {ai_response.content}")

    print(f"工具调用 (tool_calls): {ai_response.tool_calls}")

    return {"messages": [ai_response]}


    # new_message = AIMessage(content="你好，一凡。", id="assistant_1")
    # return {
    #     "messages": [new_message]
    # }

def route_after_reply(state: MessagesState) -> Literal["pause_before_tools", END]:
    if state["messages"][-1].tool_calls:
        return "pause_before_tools"
    return END

def pause_before_tools(state: MessagesState):
    print("=== 暂停前 ===")

    signal = interrupt({
        "message": "等待外部继续信号",
        "tool_calls": state["messages"][-1].tool_calls,
    })
    
    print("=== 暂停后，收到恢复信号 ===")
    print("Signal:", signal)
    
    return {}

def revise(state: MessagesState):
    print("\n--- revise 节点收到的消息 ---")
    for msg in state["messages"]:
        print(f"类型: {type(msg).__name__}, ID: {msg.id}, Content: {msg.content}")
    
    new_message = AIMessage(content="你好，刘一凡。", id="assistant_2")
    return {
        "messages": [new_message]
    }

msg_builder = StateGraph(MessagesState)
msg_builder.add_node("reply", reply)
msg_builder.add_node("pause_before_tools", pause_before_tools)
msg_builder.add_node("tools", ToolNode([multiply]))
# msg_builder.add_node("revise", revise)
msg_builder.add_edge(START, "reply")
msg_builder.add_conditional_edges("reply", route_after_reply)
msg_builder.add_edge("pause_before_tools", "tools")
msg_builder.add_edge("tools", "reply")
# msg_builder.add_edge("reply", "tools")
# msg_builder.add_edge("tools", END)
# msg_builder.add_edge("reply", "revise")
# msg_builder.add_edge("revise", END)

# checkpointer = InMemorySaver()

if __name__ == "__main__":
    db_path = str(BASE_DIR / "langgraph_interrupt.sqlite")

    config = {
        "configurable": {"thread_id": "interrupt-demo-2"},
        "recursion_limit": 6,
    }

    with SqliteSaver.from_conn_string(db_path) as checkpointer:
        msg_graph = msg_builder.compile(checkpointer=checkpointer)

        print("========== 阶段二：准备恢复 ==========")
        snapshot = msg_graph.get_state(config)
        print("恢复前待执行节点：", snapshot.next)

        result = msg_graph.invoke(Command(resume="继续"), config=config)

        print("\n========== 恢复后的完整消息列表 ==========")
        for msg in result["messages"]:
            print(f"类型: {type(msg).__name__}, ID: {msg.id}, Content: {msg.content}")

        # print("========== 发送恢复信号 (重启程序) ==========")

        # print("========== 发起初始调用 ==========")
        # msg = HumanMessage(content="请使用 multiply 工具计算 23 × 47。", id="int_1")       

        # result = msg_graph.invoke({"messages": [msg]}, config=config)

        # print("\n=== invoke 已返回 ===")
        # print(result.get("__interrupt__"))

        

    # print("################ 会话记忆与隔离实验 ################")
    # config_a = {
    #     "configurable": {"thread_id": "session-a"},
    #     "recursion_limit": 6,
    # }
    # # config_b = {
    # #     "configurable": {"thread_id": "session-b"},
    # #     "recursion_limit": 6,
    # # }

    # with SqliteSaver.from_conn_string(str(BASE_DIR / "langgraph_checkpoints.sqlite")) as checkpointer:
    #     msg_graph = msg_builder.compile(checkpointer=checkpointer)

    #     # print("\n\n========== 第 1 次运行 ==========")
    #     # msg_1 = HumanMessage(content="我叫刘一凡，训练代号是海豚928。", id="restart_1")
    #     # result_1 = msg_graph.invoke({"messages": [msg_1]}, config=config_a)
    #     # print("\n>>> 第 1 次调用最终回复:", result_1["messages"][-1].content)

    #     print("\n\n========== 第 2 次运行 ==========")
    #     msg_2 = HumanMessage(content="我叫什么名字？训练代号是什么？", id="restart_2")
    #     result_2 = msg_graph.invoke({"messages": [msg_2]}, config=config_a)
    #     print("\n>>> 第 2 次调用最终回复:", result_2["messages"][-1].content)

    # print("\n\n========== 第 3 次调用 (session-b) ==========")
    # msg_3 = HumanMessage(content="我叫什么名字？训练代号是什么？", id="a_3")
    # result_3 = msg_graph.invoke({"messages": [msg_3]}, config=config_b)
    # print("\n>>> 第 3 次调用最终回复:", result_3["messages"][-1].content)

    # print("################ 测试用例 1：需要工具 ################")
    # input_1 = {"messages": [HumanMessage(content="请使用 multiply 工具计算 23 × 47。", id="user_1")]}
    
    # try:
    #     result_1 = msg_graph.invoke(input_1, config={"recursion_limit": 10})
    #     print("\n========== 最终输出 ==========")
    #     for msg in result_1["messages"]:
    #         print(f"类型: {type(msg).__name__}, ID: {msg.id}, Content: {msg.content}")
    #         if isinstance(msg, ToolMessage):
    #             print(f"  -> 对应的 tool_call_id: {msg.tool_call_id}")
    # except Exception as e:
    #     print("\n========== 捕获到异常（图执行中断） ==========")
    #     print(f"异常类型: {type(e).__name__}")
    #     print(f"异常信息: {e}")

    # print("\n\n################ 测试用例 2：不需要工具 ################")
    # input_2 = {"messages": [HumanMessage(content="你好，请用一句话介绍你自己。", id="user_2")]}
    
    # try:
    #     result_2 = msg_graph.invoke(input_2, config={"recursion_limit": 6})
    #     print("\n========== 最终输出 ==========")
    #     for msg in result_2["messages"]:
    #         print(f"类型: {type(msg).__name__}, ID: {msg.id}, Content: {msg.content}")
    #         if isinstance(msg, ToolMessage):
    #             print(f"  -> 对应的 tool_call_id: {msg.tool_call_id}")
    # except Exception as e:
    #     print(f"运行出错: {e}")

    # print("========== 开始测试：MessagesState 数据流 ==========")
    # user_message = HumanMessage(content="请使用 multiply 工具计算 23 × 47。", id="user_1")
    # input_data = {"messages": [user_message]}

    # print("开始调用图...\n")
    # result = msg_graph.invoke(input=input_data)

    # print("\n========== 最终输出 ==========")
    # print("--- 最终 result['messages'] 遍历 ---")
    # for msg in result["messages"]:
    #     print(f"类型: {type(msg).__name__}, ID: {msg.id}, Content: {msg.content}")

    #     if isinstance(msg, ToolMessage):
    #         print(f"对应的 tool_call_id: {msg.tool_call_id}")


# def merge_traces(left: list[str], right: list[str]) -> list[str]:
#     return left + right

# class State(TypedDict):
#     graph_state: str
#     mood: Literal["happy", "sad"]
#     trace: Annotated[list[str], merge_traces]
#     branch_results: Annotated[list[str], merge_traces]
#     branch_errors: Annotated[list[str], merge_traces]
#     summary: str

# class LoopState(TypedDict):
#     count: int
#     limit: int
#     trace: Annotated[list[str], merge_traces]

# def tick(state: LoopState):
#     new_count = state["count"] + 1
#     print(f"---Tick--- 当前计数: {new_count}")
#     return {
#         "count": new_count,
#         "trace": [f"tick_{new_count}"]
#     }

# def route_tick(state: LoopState) -> Literal["tick", END]:
#     # if state["count"] < state["limit"]:
#     #     return "tick"
#     # return END
#     return "tick"

# # 构建并编译循环图
# loop_builder = StateGraph(LoopState)
# loop_builder.add_node("tick", tick)
# loop_builder.add_edge(START, "tick")
# loop_builder.add_conditional_edges("tick", route_tick)
# loop_graph = loop_builder.compile()

# if __name__ == "__main__":
#     print("========== 开始测试：循环图 ==========")
#     loop_input = {"count": 0, "limit": 3, "trace": []}
    
#     print(f"输入: {loop_input}\n")
    
#     try:
#         final_loop_state = loop_graph.invoke(loop_input, config={"recursion_limit": 5},)
        
#         print("\n========== 最终输出 ==========")
#         print(final_loop_state)
#     except GraphRecursionError as e:
#         print("\n========== 捕获到异常 ==========")
#         print(f"异常类型: {type(e).__name__}")
#         print(f"异常信息: {e}")

# # 条件边
# def decide_mood(state) -> Literal["node_2", "node_3"]:
#     print(f"--- [decide_mood] 收到的 state: {state} ---")
    
#     if state["mood"] == "happy":
#         return "node_2"
#     else:
#         return "node_3"

# # 节点
# def node_1(state):
#     print(f"---Node 1--- 收到的 state: {state}")
#     print(f"---Node 1--- 收到的 trace: {state.get('trace')}")
#     return {
#         "graph_state":state['graph_state'] +" I am",
#         "trace": ["node_1"]
#         }

# def node_2(state):
#     print(f"---Node 2--- 收到的 state: {state}")
#     print(f"---Node 2--- 收到的 trace: {state.get('trace')}")
#     time.sleep(1) 
#     try:
#         raise RuntimeError("模拟 node_2 查询失败")
#         print("---Node 2--- 完成")
#         return {
#             "branch_results":[state['graph_state'] +" happy!"],
#             "trace": ["node_2"]
#             }
#     except RuntimeError as e:
#         print(f"---Node 2--- 捕获异常: {e}")
#         return {
#             "branch_errors": [f"node_2 执行失败: {str(e)}"],
#             "trace": ["node_2_failed"]
#         }

# def node_3(state):
#     print(f"---Node 3--- 收到的 state: {state}")
#     print(f"---Node 3--- 收到的 trace: {state.get('trace')}")
#     print("---Node 3--- 完成")
#     return {
#         "branch_results":[state['graph_state'] +" sad!"],
#         "trace": ["node_3"]
#         }

# def summarize(state):
#     print(f"\n---Summarize--- 入口收到的状态:\n{state}")
#     branch_results = state.get("branch_results", [])
#     branch_errors = state.get("branch_errors", [])

#     summary_lines = ["========== 最终汇总报告 =========="]
#     if branch_results:
#         summary_results = "成功结果:\n" + "\n".join(f"- {b}" for b in branch_results)
#         summary_lines.append(summary_results)
#     else:
#         summary_lines.append("(无成功结果)")
#     if branch_errors:
#         summary_errors = "失败结果:\n" + "\n".join(f"- {b}" for b in branch_errors)
#         summary_lines.append(summary_errors)
#     else:
#         summary_lines.append("(无失败结果)")

#     return {
#         "summary": "\n\n".join(summary_lines),
#         "trace": ["summarize"]
#     }
    

# # 构建图
# builder = StateGraph(State)
# builder.add_node("node_1", node_1)
# builder.add_node("node_2", node_2)
# builder.add_node("node_3", node_3)
# builder.add_node("summarize", summarize)
# builder.add_edge(START, "node_1")
# # builder.add_conditional_edges("node_1", decide_mood)
# builder.add_edge("node_1","node_2")
# builder.add_edge("node_1","node_3")
# # builder.add_edge("node_2", END)
# # builder.add_edge("node_3", END)
# builder.add_edge(["node_2", "node_3"], "summarize")
# builder.add_edge("summarize", END)

# # 编译图
# graph = builder.compile()

# if __name__ == "__main__":
#     print("========== 开始运行 ==========")
#     input_data = {
#         "graph_state": "Hi, this is Yifan.",
#         "mood": "happy",
#         "trace": ["start"],
#         "branch_results": [],
#         "branch_errors": [],
#         "summary": ""
#     }
    
#     final_state = graph.invoke(input_data)
    
#     # print("\n========== 最终输出 ==========")
#     # print(json.dumps(final_state, ensure_ascii=False, indent=2))
#     # print(f"\n最终 trace 列表内容: {final_state['trace']}")
#     print(type(final_state["summary"]))
#     print(final_state["summary"])
#     # print("========== 第一次运行: mood = happy ==========")
#     # result_happy = graph.invoke({"graph_state": "Hi, this is Yifan.", "mood": "happy"})
#     # print(f"最终输出: {result_happy}\n")

#     # print("========== 第二次运行: mood = sad ==========")
#     # result_sad = graph.invoke({"graph_state": "Hi, this is Yifan.", "mood": "sad"})
#     # print(f"最终输出: {result_sad}")