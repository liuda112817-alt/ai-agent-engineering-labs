from concurrent.futures import ThreadPoolExecutor
import os
import json
import time
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com"
)

def get_stock(sku: str):
    if type(sku) is not str:
        raise TypeError(f"参数 'sku' 类型错误：预期为 'str'，实际收到的是 '{type(sku).__name__}'")
    
    print(f"[get_stock] 开始查询 {sku}...")
    if sku == "SKU-001":
        time.sleep(2)
    elif sku == "SKU-002":
        time.sleep(0.1) 

    stock_db = {
        "SKU-001" : 8,
        "SKU-002" : 0,
    }

    if sku not in stock_db:
        raise ValueError(f"{sku}商品不存在")    
    
    print(f"[get_stock] 查询完成: {sku}")
    return {"sku" : sku, "stock" : stock_db[sku]}

tool_registry = {"get_stock" : get_stock,}

tools = [
    {
        "type": "function",
        "name": "get_stock",
        "description": "查询商品库存数量",
        "parameters": {
            "type": "object",
            "properties": {
                "sku": {
                    "type": "string",
                    "description": "商品编号，如 SKU-001",
                },
            },
            "required": ["sku"],
        },
    },
]

def execute_tool_call(name, arguments_json, call_id):
    target_function = tool_registry.get(name)
    if target_function is None:
        error_result = {
            "ok": False,
            "error": "tool_not_found",
            "message": f"{name}工具不存在"
        }

        return {
            "type": "function_call_output",
            "call_id": call_id,
            "output": json.dumps(error_result,ensure_ascii=False)
        }
    try:
        kwargs = json.loads(arguments_json)
    except json.JSONDecodeError as e:
        error_result = {
            "ok": False,
            "error": "json_decode_error",
            "message": f"参数 JSON 解析失败: {str(e)}"
        }
        return {
            "type": "function_call_output",
            "call_id": call_id,
            "output": json.dumps(error_result, ensure_ascii=False)
        }
    try:
        result_dict = target_function(**kwargs)
        output_str = json.dumps(result_dict,ensure_ascii=False)
    except Exception as e:
        error_result = {
            "ok": False,
            "error": "tool_execution_error",
            "message": str(e)
        }
        output_str = json.dumps(error_result, ensure_ascii=False)
    return {
        "type": "function_call_output",
        "call_id": call_id,
        "output": output_str
    }

def execute_tool_call_with_timeout(pool, future_cache, name, arguments_json, call_id, timeout):
    try:
        kwargs = json.loads(arguments_json)
        stable_args = json.dumps(kwargs, sort_keys=True, separators=(',', ':'))
    except json.JSONDecodeError:
        stable_args = arguments_json
    
    cache_key = (name, stable_args)

    if cache_key in future_cache:
        print(f"复用相同参数的查询: {cache_key}")
        future = future_cache[cache_key]
    else:
        print(f"提交新任务: {cache_key}")
        future = pool.submit(execute_tool_call, name, arguments_json, call_id)
        future_cache[cache_key] = future


    try:
        base_result = future.result(timeout=timeout)
        return {
            "type": "function_call_output",
            "call_id": call_id,
            "output": base_result["output"]
        }
    except TimeoutError:
        timeout_result = {
            "ok" : False,
            "error" : "tool_timeout",
            "message" : "等待工具结果超时",
        }
        return {
            "type": "function_call_output",
            "call_id": call_id,
            "output": json.dumps(timeout_result, ensure_ascii=False),
        }

    # future = pool.submit(execute_tool_call, name, arguments_json, call_id)

    # try:
    #     return future.result(timeout=timeout)
    # except TimeoutError:
    #     timeout_result = {
    #         "ok" : False,
    #         "error" : "tool_timeout",
    #         "message" : "等待工具结果超时",
    #     }
    #     return {
    #         "type": "function_call_output",
    #         "call_id": call_id,
    #         "output": json.dumps(timeout_result, ensure_ascii=False),
    #     }


def run_agent(user_input, max_turns=4):
    input_list = [{"role": "user", "content": user_input}]
    agent_run_future_cache = {}

    with ThreadPoolExecutor(max_workers=2) as pool:
        for turn in range(max_turns):
            print(f"\n--- 第 {turn + 1} 次请求模型 ---")

            response = client.responses.create(
                model="deepseek-flash",
                tools=tools,
                input=input_list,
            )

            input_list += response.output

            tool_calls = [item for item in response.output if item.type == "function_call"]

            if not tool_calls:
                return response.output_text
                # print("\n Agent 最终回复:")
                # print(response.output_text)
                # break

            for tool_call in tool_calls:
                print(f"模型请求调用工具: {tool_call.name}，参数: {tool_call.arguments}")
                output_tiem = execute_tool_call_with_timeout(
                    pool=pool,
                    future_cache=agent_run_future_cache,
                    name=tool_call.name,
                    arguments_json=tool_call.arguments, 
                    call_id=tool_call.call_id, 
                    timeout=1,
                )
                input_list.append(output_tiem)
        # else:
        #     print(f"\n 已达到最大请求次数 ({max_turns}次)，模型仍在尝试调用工具，强制终止。")
        else:
            raise RuntimeError(f"Agent 达到最大请求次数上限 ({max_turns}次)，但模型仍在请求工具调用，强制终止。")

if __name__ == "__main__":
    prompt = "请帮我查询 SKU-001 的库存。"
    print(" 第一次调用 run_agent")
    try:
        answer1 = run_agent(prompt, max_turns=4)
        print("\n 第一次 Agent 最终回复:")
        print(answer1)
    except Exception as e:
        print(f"\n 第一次运行失败: {e}")

    time.sleep(1)

    print(" 第二次调用 run_agent（完全相同的提示词）")
    try:
        answer2 = run_agent(prompt, max_turns=1)
        print("\n 第二次 Agent 最终回复:")
        print(answer2)
    except Exception as e:
        print(f"\n 第二次运行失败: {e}")


# input_list = [{"role": "user", "content": "请使用库存工具分别查询 SKU-001 和 SKU-002，告诉我哪个商品有货。"}]

# max_turns = 4

# agent_run_future_cache ={}

# with ThreadPoolExecutor(max_workers=2) as pool:
#     for turn in range(max_turns):
#         print(f"\n--- 第 {turn + 1} 次请求模型 ---")

#         response = client.responses.create(
#             model="deepseek-flash",
#             tools=tools,
#             input=input_list,
#         )

#         input_list += response.output

#         tool_calls = [item for item in response.output if item.type == "function_call"]

#         if not tool_calls:
#             print("\n Agent 最终回复:")
#             print(response.output_text)
#             break

#         for tool_call in tool_calls:
#             print(f"模型请求调用工具: {tool_call.name}，参数: {tool_call.arguments}")
#             output_tiem = execute_tool_call_with_timeout(
#                 pool=pool,
#                 future_cache=agent_run_future_cache,
#                 name=tool_call.name,
#                 arguments_json=tool_call.arguments, 
#                 call_id=tool_call.call_id, 
#                 timeout=1,
#             )
#             input_list.append(output_tiem)
#     else:
#         print(f"\n 已达到最大请求次数 ({max_turns}次)，模型仍在尝试调用工具，强制终止。")

# if __name__ == "__main__":
    # print("=== 开始本地库存查询测试 ===")

    # start_time = time.perf_counter()

    # res1 = execute_tool_call("get_stock", '{"sku": "SKU-001"}', "call_1")
    # print(f"结果1：{res1['output']}")

    # res2 = execute_tool_call("get_stock", '{"sku": "SKU-002"}', "call_2")
    # print(f"结果2：{res2['output']}")

    # end_time = time.perf_counter()

    # total_time = end_time - start_time

    # print(f"\n=== 测试结束 ===")
    # print(f"两次查询总耗时: {total_time:.4f} 秒")

    # print("=== 开始线程池超时测试 ===")

    # start_time = time.perf_counter()

    # with ThreadPoolExecutor(max_workers=2) as pool:
    #     print(f" 提交任务 A (SKU-001)...")
    #     future_a = pool.submit(execute_tool_call, "get_stock", '{"sku": "SKU-001"}', "call_1")

    #     print(f" 提交任务 B (SKU-002)...")
    #     future_b = pool.submit(execute_tool_call, "get_stock", '{"sku": "SKU-002"}', "call_2")

    #     try:
    #         print(f" 尝试等待任务 B 的结果 (最多等1秒)...")
    #         result_b = future_b.result(timeout=1)
    #         print("任务 B 的结果:", result_b)
    #     except TimeoutError:
    #         print(f"\n 捕获到任务 B 的 TimeoutError！")

    #         print("B 正在运行：", future_b.running())
    #         print("B 已结束：", future_b.done())
    #         print("取消 B 是否成功：", future_b.cancel())
    #         print("B 已取消：", future_b.cancelled())

    #         print("\n(注意：任务 A 此时依然在后台默默执行中...)")
    #         print("A 正在运行：", future_a.running())   


        # print("\n--- 测试 1: 触发超时 ---")
        # res_timeout = execute_tool_call_with_timeout(
        #     pool=pool,
        #     name="get_stock",
        #     arguments_json='{"sku": "SKU-001"}', 
        #     call_id="call_timeout_1", 
        #     timeout=3,
        # )
        # elapsed = time.perf_counter() - start_time
        # print(f"用时{elapsed:.4f} 秒")
        # print("返回结果:", json.dumps(res_timeout, ensure_ascii=False, indent=2))


    #     future = pool.submit(execute_tool_call, "get_stock", '{"sku": "SKU-001"}', "call_1")

    #     try:
    #         print("准备等待，任务是否已结束：", future.done())
    #         result = future.result(timeout=1)
    #     except TimeoutError:
    #         elapsed = time.perf_counter() - start_time
    #         print(f"已经超时: 用时{elapsed:.4f} 秒")

    #         print("取消是否成功：", future.cancel())
    #         print("任务是否仍在运行：", future.running())
    #         print("任务是否已经结束：", future.done())
    
    # elapsed_after = time.perf_counter() - start_time
    # print(f"离开 with 块，此时已经过时间: {elapsed_after:.4f} 秒")

    # print("结束后的任务状态：", future.done())
    # print("再次获取结果：", future.result())
