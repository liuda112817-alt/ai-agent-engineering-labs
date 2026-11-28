import json
import time
from pathlib import Path
from typing import Literal
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_deepseek import ChatDeepSeek
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.sqlite import SqliteSaver

load_dotenv()

# 数据库放在脚本所在目录，克隆到任何路径都能运行
BASE_DIR = Path(__file__).resolve().parent

llm = ChatDeepSeek(
    model="deepseek-flash",
    timeout=30,
    max_retries=0,
)

def get_stock(sku: str):
    """查询商品库存数量"""
    if type(sku) is not str:
        raise TypeError(f"参数 'sku' 类型错误：预期为 'str'，实际收到的是 '{type(sku).__name__}'")
    
    print(f"[get_stock] 开始查询 {sku}...")

    stock_db = {
        "SKU-001" : 8,
        "SKU-002" : 0,
    }

    if sku not in stock_db:
        raise ValueError(f"{sku}商品不存在")    
    
    print(f"[get_stock] 查询完成: {sku}")

    return {"sku" : sku, "stock" : stock_db[sku]}

TOOLS_REGISTRY = {
    "get_stock": get_stock
}

llm_with_tools = llm.bind_tools(list(TOOLS_REGISTRY.values()))

def model_node(state: MessagesState):
    print("--- 模型节点收到的消息 ---")
    for msg in state["messages"]:
        print(f"类型: {type(msg).__name__}, ID: {msg.id}, Content: {msg.content}")
    
    print("\n--- 正在调用 DeepSeek 模型... ---")
    ai_response = llm_with_tools.invoke(state["messages"])

    if ai_response.tool_calls:
        print(f"模型决定调用工具: {[tc['name'] for tc in ai_response.tool_calls]}")
    else:
        print(f"模型生成最终回复: {ai_response.content}")

    # print(f"\n--- 模型返回对象信息 ---")
    # print(f"类型: {type(ai_response).__name__}")
    # print(f"ID: {ai_response.id}")
    # print(f"内容: {ai_response.content}")
    # print(f"工具调用: {ai_response.tool_calls}")

    return {"messages": [ai_response]}

def tool_node (state: MessagesState):
    tool_messages = []
    last_message = state["messages"][-1]

    for tool_call in last_message.tool_calls:
        name = tool_call["name"]
        args = tool_call["args"]
        call_id = tool_call["id"]

        print(f"[工具节点] 拦截到调用请求: {name}({args})")
    
        func = TOOLS_REGISTRY.get(name)

        current_status = "success" 

        if not func:
            result_str = json.dumps({"error": f"调用的工具{name}不存在"}, ensure_ascii=False)
            current_status = "error"
        else:
            try:
                result = func(** args)
                result_str = json.dumps(result, ensure_ascii=False)
            except Exception as e:
                result_str = json.dumps({"error": str(e)}, ensure_ascii=False)
                current_status = "error"
        
        tool_msg = ToolMessage(
            content=result_str,
            tool_call_id=call_id,
            status=current_status,
        )

        print(f"[ToolMessage 检查] status: {tool_msg.status}")
        print(f"[ToolMessage 检查] content: {tool_msg.content}")
        print(f"[ToolMessage 检查] tool_call_id: {tool_msg.tool_call_id}")

        tool_messages.append(tool_msg)
    
    return {"messages": tool_messages}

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

builder = StateGraph(MessagesState)
builder.add_node("model", model_node)
builder.add_node("tools", tool_node)
builder.add_node("pause_before_tools", pause_before_tools)

builder.add_edge(START, "model")
builder.add_conditional_edges("model", route_after_reply)
builder.add_edge("pause_before_tools", "tools")
builder.add_edge("tools", "model")

if __name__ == "__main__":
    db_path = str(BASE_DIR / "langgraph_inventory_checkpoints.sqlite")

    config = {
        "configurable": {"thread_id": "inventory-final-1"},
        "recursion_limit": 6,
    }

    with SqliteSaver.from_conn_string(db_path) as checkpointer:
        graph = builder.compile(checkpointer=checkpointer)

        snapshot = graph.get_state(config)

        if snapshot.next:
            # 上一次运行停在 interrupt，这里直接发恢复信号
            print("========== 检测到中断的检查点，恢复执行 ==========")
            print(f"恢复前待执行节点：{snapshot.next}")
            result = graph.invoke(Command(resume="继续"), config=config)
        else:
            # 全新 thread：先跑一轮，模型会在调用工具之前暂停
            print("========== 库存 Agent 启动 ==========")
            user_input = "请查询 SKU-001 和 SKU-002 的库存，告诉我哪个有货。"
            inputs = {"messages": [HumanMessage(content=user_input, id=f"user-{int(time.time())}")]}
            state = graph.invoke(inputs, config=config)

            print("\n=== invoke 已返回（图已暂停） ===")
            print("中断信息:", state.get("__interrupt__"))
            print("待执行节点:", graph.get_state(config).next)

            result = graph.invoke(Command(resume="继续"), config=config)

        print("\n========== 完整消息链 ==========")
        for msg in result["messages"]:
            print(f"类型: {type(msg).__name__}, 内容: {msg.content}")
