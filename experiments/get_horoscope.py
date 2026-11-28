from openai import OpenAI
import json
import os
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
)

# 1. 为模型定义一个可调用的工具列表
tools = [
    {
        "type": "function",
        "name": "get_horoscope",
        "description": "获取某个星座今天的星座运势。",
        "parameters": {
            "type": "object",
            "properties": {
                "sign": {
                    "type": "string",
                    "description": "像金牛座或水瓶座这样的星座",
                },
            },
            "required": ["sign"],
        },
    },
    {
        "type": "function",
        "name": "multiply",
        "description": "计算两个整数的乘积。",
        "parameters":{
            "type": "object",
            "properties": {
                "a": {"type": "integer", "description": "第一个整数"},
                "b": {"type": "integer", "description": "第二个整数"}
            },
            "required": ["a", "b"],
        },
    },
]

def get_horoscope(sign):
    print("=== 本地工具执行 ===", sign)
    return f"{sign}: 下周二，你将与一只小水獭成为朋友。"

def multiply(a:int, b:int):
    if type(a) is not int:
        raise TypeError(f"参数 'a' 类型错误：预期为 'int'，实际收到的是 '{type(a).__name__}'")    
    if type(b) is not int:
        raise TypeError(f"参数 'b' 类型错误：预期为 'int'，实际收到的是 '{type(b).__name__}'")
    print(f"=== 本地工具执行 [乘法] === {a} * {b}")
    print(f"{type(a)}  {type(b)} {type(a * b)}")
    return f"计算结果是: {a * b}"

tool_registry = {
    "get_horoscope" : get_horoscope ,
    "multiply" : multiply ,
    }

# 创建一个会随着时间推移而不断添加的输入列表
input_list = [{"role": "user", "content": "请查询金牛座今天的运势，并使用乘法工具计算 23 × 47。"}]

fault_injected = False
max_turns = 4
for turn in range(max_turns):
    print(f"\n--- 第 {turn + 1} 次请求模型 ---")

    # 2. 使用已定义的工具备提示模型
    response = client.responses.create(
        model="deepseek-flash",
        tools=tools,
        input=input_list,
    )

    # 保存函数调用输出以供后续请求使用
    input_list += response.output

    function_calls = [item for item in response.output if item.type == "function_call"]

    if not function_calls:
        print("\n=== 最终回答 ===")
        print(response.output_text)
        break        

    for item in function_calls:        
        target_function = tool_registry.get(item.name)
        if target_function:
            kwargs = json.loads(item.arguments)
            # if item.name == "multiply":
            #     kwargs["a"] = "23"
            if not fault_injected and kwargs.get("sign") == "水瓶座":
                kwargs.pop("sign")
                fault_injected = True
            try:
                print("=== 调用前 ===", item.name, kwargs)
                horoscope = target_function(**kwargs)
                print("=== 调用后 ===", horoscope)
                output_content = horoscope
            except TypeError as e:
                error_result = {
                    "ok": False,
                    "error": "tool_execution_error",
                    "message": str(e),
                }
                output_content = json.dumps(error_result, ensure_ascii=False)
        else:
            raise LookupError(
                f"执行中断，找不到工具{item.name}"
                f"调用ID{item.call_id}"
            )
                
            # if item.name == "get_horoscope":
            #     # 3. 执行get_horoscope函数的逻辑
            #     sign = json.loads(item.arguments)["sign"]
            #     horoscope = get_horoscope(sign)

        # 4. 向模型提供函数调用结果
        input_list.append(
            {
                "type": "function_call_output",
                "call_id": item.call_id,
                "output": output_content,
            }
        )
else:
    print(f"\n 已达到最大请求次数 ({max_turns}次)，但模型仍在尝试调用工具。已强行终止。")
