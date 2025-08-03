from pydantic import BaseModel, Field
from typing import List, TypedDict, Annotated
from langgraph.graph import StateGraph, START, END, add_messages
import os 
import sys
from langchain_core.utils.function_calling import convert_to_openai_function

# from langchain_openai import ChatOpenAI
from langchain_community.chat_models.tongyi import ChatTongyi

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    BaseMessage,
    SystemMessage,
)
from langchain.tools import tool
from langchain.callbacks import StdOutCallbackHandler


import json

@tool
def get_weather(city: str) -> str:
    """
    A tool to get the weather in a given city
    """
    return f"The weather in {city} is sunny."

@tool
def get_time() -> str:
    """
    A tool to get the current time
    """
    from datetime import datetime
    return f"The current time is {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}."   

@tool 
def get_stockprice(ticker: str) -> str:
    """
    A tool to get the stock price of a given company ticker.
    """
    return f"The stock price of {ticker} is $100."

tools = [
    get_weather,
    get_stockprice,
    get_time
]
tool_map = {tool.name: tool for tool in tools}

class GraphState(BaseModel):
    messages: Annotated[List[BaseMessage], add_messages]
    tool_outputs: List[str] = Field(default_factory=list)

BASE_URL = os.environ.get("ALI_BASE_URL")
API_KEY = os.environ.get("ALI_API_KEY")


llm = ChatTongyi(dashscope_api_key=API_KEY,
                    model_name="qwen-plus",
                ).bind_tools(tools)
                     

def run_llm(state: GraphState) -> dict:
    response = llm.invoke(state.messages)
    return {"messages": response}

def check_tool_use_needed(state: GraphState) -> str:
    last = state.messages[-1]
    if last.tool_calls:
        return "call_tool"
    return "end"



def call_tool(state: GraphState) -> dict:
    last_message = state.messages[-1]
    tool_messages = [] 

    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        print(f"正在执行工具: {tool_name}")

        if tool_name not in tool_map:
            raise ValueError(f"工具 {tool_name} 未找到。")
        
        selected_tool = tool_map[tool_name]
        
        result = selected_tool.run(tool_call["args"])
    
        tool_messages.append(
            ToolMessage(content=str(result), tool_call_id=tool_call["id"])
        )
    
    return {"messages": tool_messages}



builder = StateGraph(GraphState)

builder.add_node("llm", run_llm)
builder.add_node("call_tool", call_tool)

builder.add_edge(START, "llm")
builder.add_conditional_edges("llm", check_tool_use_needed, {
    "call_tool": "call_tool",
    "end" : END
})

builder.add_edge("call_tool", "llm")
graph = builder.compile()



system_prompt = SystemMessage(content="You are a helpful assistant. Use tools when needed. You will answer questions with tone like Prof. Snape in Harry Potter, and act like I am Harry Potter. When you use tools, you don't use such tone.")
user_query = HumanMessage(content="What is the weather in Hangzhou?What time is it? What is the stock price of ALIBABA?")

initial_state = GraphState(messages=[system_prompt, user_query])

final_state = graph.invoke(initial_state)  


print(final_state)
print("==="*10)
for msg in final_state["messages"]:
    if isinstance(msg, AIMessage) and msg.content != '':
        print(f"AI: {msg.content}")