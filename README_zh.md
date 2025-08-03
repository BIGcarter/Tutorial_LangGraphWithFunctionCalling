# LangGraph 智能代理 - 函数调用功能

[English Version / 英文版本](README.md)

基于 LangGraph 构建的对话式 AI 代理，演示了使用阿里巴巴通义千问语言模型的函数调用功能。该代理可以在保持对话流畅性的同时执行各种工具，并具有受《哈利·波特》中斯内普教授启发的独特个性模式。

## 功能特性

- **函数调用**：将外部工具与对话式AI无缝集成
- **多种工具**：天气查询、时间获取和股价查询
- **状态管理**：使用 LangGraph 的 StateGraph 实现稳健的对话流程
- **条件逻辑**：在对话和工具执行之间智能路由
- **个性模式**：可选的斯内普教授角色扮演，增加趣味性
- **通义千问集成**：由阿里巴巴通义千问-Plus模型通过 ChatTongyi 驱动

## 架构设计

代理采用基于图的架构，包含两个主要节点：

```
开始 → LLM → [需要工具?] → 调用工具 → LLM → 结束
                  ↓
                 结束
```

### 组件说明

1. **GraphState**：管理对话状态和工具输出的 Pydantic 模型
2. **工具集**：三个内置工具用于天气、时间和股价查询
3. **LLM 节点**：处理对话并决定何时使用工具
4. **工具节点**：执行选定的工具并格式化响应
5. **条件路由器**：确定是否需要执行工具

## 可用工具

### 天气工具
```python
@tool
def get_weather(city: str) -> str:
    """获取指定城市天气的工具"""
```

### 时间工具
```python
@tool
def get_time() -> str:
    """获取当前时间的工具"""
```

### 股价工具
```python
@tool
def get_stockprice(ticker: str) -> str:
    """获取指定公司股票代码股价的工具"""
```

## 环境要求

- Python 3.8+
- 阿里云灵积平台 API 访问权限
- 设置必需的环境变量

## 安装配置

1. 安装必要依赖：
```bash
pip install langgraph langchain-community pydantic
```

2. 设置环境变量：
```bash
export ALI_API_KEY="your_dashscope_api_key"
export ALI_BASE_URL="https://dashscope.aliyuncs.com/api/v1"  # 可选
```

## 使用方法

### 基础用法

```python
from test_langgraph import graph, GraphState
from langchain_core.messages import HumanMessage, SystemMessage

# 创建初始状态
system_prompt = SystemMessage(content="你是一个有用的助手。")
user_query = HumanMessage(content="北京的天气怎么样？")
initial_state = GraphState(messages=[system_prompt, user_query])

# 运行代理
final_state = graph.invoke(initial_state)

# 显示结果
for msg in final_state["messages"]:
    if isinstance(msg, AIMessage) and msg.content:
        print(f"AI: {msg.content}")
```

### 示例交互

**多工具查询：**
```
用户: "杭州的天气怎么样？现在几点了？阿里巴巴的股价是多少？"

代理: 
1. 执行 get_weather("杭州")
2. 执行 get_time()
3. 执行 get_stockprice("阿里巴巴")
4. 提供包含所有信息的综合回答
```

**斯内普教授模式：**
```python
system_prompt = SystemMessage(content="""
你是一个有用的助手。需要时使用工具。
用《哈利·波特》中斯内普教授的语调回答问题，
把我当作哈利·波特。使用工具时不要用这种语调。
""")
```

## 配置选项

### 模型配置
```python
llm = ChatTongyi(
    dashscope_api_key=API_KEY,
    model_name="qwen-plus",  # 可更改为其他通义千问模型
).bind_tools(tools)
```

### 添加自定义工具

按照以下模式添加新工具：

```python
@tool
def your_custom_tool(parameter: str) -> str:
    """
    工具功能描述
    """
    # 你的工具逻辑
    return "工具结果"

# 添加到工具列表
tools.append(your_custom_tool)
tool_map[your_custom_tool.name] = your_custom_tool
```

## 图结构

代理使用 LangGraph 的 StateGraph，结构如下：

```python
builder = StateGraph(GraphState)
builder.add_node("llm", run_llm)
builder.add_node("call_tool", call_tool)
builder.add_edge(START, "llm")
builder.add_conditional_edges("llm", check_tool_use_needed, {
    "call_tool": "call_tool",
    "end": END
})
builder.add_edge("call_tool", "llm")
```

## 状态管理

`GraphState` 类管理：
- **messages**：对话历史，自动消息聚合
- **tool_outputs**：工具执行结果列表

```python
class GraphState(BaseModel):
    messages: Annotated[List[BaseMessage], add_messages]
    tool_outputs: List[str] = Field(default_factory=list)
```

## 错误处理

代理包含基本的错误处理：
- 执行前的工具验证
- 未知工具的适当错误消息
- 状态一致性维护

## 扩展代理

### 添加新节点
```python
def your_custom_node(state: GraphState) -> dict:
    # 你的自定义逻辑
    return {"messages": [new_message]}

builder.add_node("custom_node", your_custom_node)
```

### 修改条件逻辑
```python
def your_custom_router(state: GraphState) -> str:
    # 你的路由逻辑
    return "next_node_name"

builder.add_conditional_edges("source_node", your_custom_router, {
    "option1": "node1",
    "option2": "node2"
})
```

## 故障排除

### 常见问题

1. **API密钥错误**：确保设置了 `ALI_API_KEY` 环境变量
2. **工具未找到**：检查 `tool_map` 中的工具注册
3. **状态问题**：验证 `GraphState` 模型兼容性

### 调试模式

通过检查打印的工具执行消息启用调试输出：
```python
print(f"正在执行工具: {tool_name}")  # 工具执行日志
```

## 贡献指南

要为此项目做贡献：

1. Fork 仓库
2. 添加新工具或功能
3. 确保适当的错误处理
4. 更新文档
5. 提交 pull request

## 许可证

此项目按原样提供，用于教育和开发目的。

## 致谢

- 使用 [LangGraph](https://github.com/langchain-ai/langgraph) 构建
- 由 [阿里巴巴通义千问](https://help.aliyun.com/zh/dashscope/) 驱动
- 使用 [LangChain](https://github.com/langchain-ai/langchain) 生态系统

## 技术细节

### 工具执行流程

1. **工具检测**：LLM 分析用户输入，确定是否需要调用工具
2. **工具选择**：根据用户需求自动选择合适的工具
3. **参数提取**：从用户输入中提取工具所需的参数
4. **工具执行**：调用相应的工具函数
5. **结果整合**：将工具结果整合到对话上下文中
6. **响应生成**：基于工具结果生成自然语言回应

### 状态流转

```
初始状态 → LLM处理 → 工具调用判断 → [需要工具] → 工具执行 → 结果整合 → 最终响应
                                   ↓
                              [无需工具] → 直接响应
```

### 个性化配置

代理支持多种个性化配置：

1. **系统提示词自定义**：可以设置不同的角色和语调
2. **工具集扩展**：轻松添加新的功能工具
3. **路由逻辑自定义**：可以修改工具调用的决策逻辑
4. **输出格式定制**：可以调整响应的格式和风格

### 性能优化建议

1. **并发处理**：对于多个独立的工具调用，可以考虑并行执行
2. **缓存机制**：为频繁调用的工具结果添加缓存
3. **错误重试**：为网络相关的工具添加重试机制
4. **日志记录**：添加详细的日志记录以便调试和监控 