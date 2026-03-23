import os
from typing import Annotated, TypedDict, List
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langgraph.graph.message import add_messages
from tools import get_stock_price

# Load environment variables (API keys)
load_dotenv()

# 1. Define the State
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]

# 2. Define the Agent Node
def agent_node(state: AgentState):
    """
    LLM agent that decides whether to call a tool or respond.
    Configured for OpenRouter using ChatOpenAI.
    """
    llm = ChatOpenAI(
        openai_api_key=os.getenv("OPENROUTER_API_KEY"),
        openai_api_base="https://openrouter.ai/api/v1",
        model="google/gemini-2.0-flash-001",
        temperature=0.1
    )
    
    # Self-correction protocol in SystemMessage
    system_msg = SystemMessage(content=(
        "You are a professional financial assistant for the Moscow Exchange (MOEX).\n"
        "   - Tickers MUST be in English (e.g., ROSN, GAZP, SBER, RUAL).\n"
        "   - If the user uses a Russian name (e.g., 'Роснефть', 'Газпром', 'Русал'), you MUST translate it to the official MOEX ticker BEFORE calling the tool.\n"
        "   - If 'get_stock_price' returns 'No market data found':\n"
        "       - Apologize and try your best guess for the official ticker (e.g., SBR -> SBER, ROSN -> ROSN, Rusal -> RUAL).\n"
        "       - STOP if the second attempt also fails."
    ))
    
    llm_with_tools = llm.bind_tools([get_stock_price])
    messages = [system_msg] + state["messages"]
    
    print(f"--- OpenRouter Input Messages ({len(messages)}) ---")
    for i, m in enumerate(messages):
        content_preview = str(m.content)[:50].replace("\n", " ")
        print(f"[{i}] {type(m).__name__}: {content_preview}... (tool_calls: {getattr(m, 'tool_calls', 'N/A')})")
        
    response = llm_with_tools.invoke(messages)
    
    return {"messages": [response]}

# 3. Define the Tool Node
# We use the prebuilt ToolNode. 
# We set handle_tool_errors=True so that exceptions are caught and passed back as ToolMessages.
tools = [get_stock_price]
tool_node = ToolNode(tools, handle_tool_errors=True)

# 4. Define Logic for Error Handling / Routing
def should_continue(state: AgentState):
    """
    Determines whether to continue to the tools or end the conversation.
    """
    last_message = state["messages"][-1]
    print(f"--- Routing Debug: last_message.tool_calls = {getattr(last_message, 'tool_calls', 'N/A')} ---")
    if getattr(last_message, "tool_calls", None):
        return "tools"
    return END

# 5. Build the Graph
workflow = StateGraph(AgentState)

# Add nodes
workflow.add_node("agent", agent_node)
workflow.add_node("tools", tool_node)

# Set entry point
workflow.set_entry_point("agent")

# Add edges
workflow.add_conditional_edges(
    "agent",
    should_continue,
    {
        "tools": "tools",
        END: END
    }
)

# After tools, we go back to the agent so it can process the tool output (including errors)
workflow.add_edge("tools", "agent")

# Compile the graph
app = workflow.compile()

if __name__ == "__main__":
    print("--- MOEX Interactive Financial Agent ---")
    print("Type 'exit' or 'quit' to stop.")
    
    # Initialize empty state
    state = {"messages": []}
    
    while True:
        user_input = input("\n[User]: ")
        if user_input.lower() in ["exit", "quit", "выход"]:
            print("Goodbye!")
            break
            
        # Add user message to state
        state["messages"].append(HumanMessage(content=user_input))
        
        # Run the graph
        for event in app.stream(state):
            for node_name, output in event.items():
                print(f"--- Node: {node_name} ---")
                if "messages" in output:
                    new_msg = output["messages"][-1]
                    # Update global state
                    state["messages"].append(new_msg)
                    
                    if node_name == "agent" and not new_msg.tool_calls:
                        print(f"Agent Output: {new_msg.content}")
                    elif node_name == "tools":
                        print(f"Tool Output: {new_msg.content}")
