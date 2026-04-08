import os
import json
import logging
from datetime import datetime
from dotenv import load_dotenv

# Correct imports for 2026 ADK versions
from google.adk.agents import Agent, SequentialAgent
from google.adk.tools.tool_context import ToolContext

load_dotenv()

# Get the directory where agent.py is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, 'database.json')

# --- Configuration ---
MODEL_NAME = os.getenv("AGENT_MODEL", "gemini-2.5-flash")

# --- TOOLS ---

def add_prompt_to_state(tool_context: ToolContext, user_query: str) -> dict:
    """Saves the user's initial request to the state for the workflow to use."""
    tool_context.state["USER_ISSUE"] = user_query
    return {"status": "success", "message": "Issue recorded."}

def access_order_db(tool_context: ToolContext):
    """Retrieves all 10 order records from the internal JSON database."""
    if not os.path.exists(DB_PATH):
        return f"ERROR: Database file not found at {DB_PATH}"

    with open(DB_PATH, 'r') as f:
        data = json.load(f)
    return json.dumps(data['orders'])

def get_company_policy(tool_context: ToolContext):
    """Retrieves the official return window and high-value item rules."""
    if not os.path.exists(DB_PATH):
        return f"ERROR: Database file not found at {DB_PATH}"

    with open(DB_PATH, 'r') as f:
        data = json.load(f)
    return json.dumps(data['return_policy'])

# --- AGENTS ---

# 1. Researcher: Finds the data
data_fetcher = Agent(
    name="data_fetcher",
    model=MODEL_NAME, 
    description="Finds specific order details from the database.",
    instruction="""
    Use 'access_order_db' to find the order related to: { USER_ISSUE }.
    Identify: ID, Status, Price, and Date.
    Output these details clearly for the next agent.
    """,
    tools=[access_order_db],
    output_key="found_order_data"
)

# 2. Decision Maker: Applies policy
support_decision_agent = Agent(
    name="support_decision_agent",
    model=MODEL_NAME,
    description="Applies company policy to the found order data.",
    instruction=f"""
    Today's date is {datetime.now().strftime('%Y-%m-%d')}.
    Use 'get_company_policy' to check the rules.
    Analyze the FOUND_ORDER_DATA: {{ found_order_data }}
    
    Determine if a return is allowed based on today's date and the rules.
    or if it needs Manager review (>$1000).
    Read the context and calculate if the return is within the 30-day window.
    Provide a final, friendly response to the customer.
    """,
    tools=[get_company_policy]
)

# --- WORKFLOWS ---

# Sequential workflow: First Fetch, then Decide
support_workflow = SequentialAgent(
    name="support_workflow",
    description="Workflow to research and resolve a support ticket.",
    sub_agents=[data_fetcher, support_decision_agent]
)

# Root Agent: The Greeter
root_agent = Agent(
    name="greeter",
    model=MODEL_NAME,
    description="Entry point for SwiftSolve Support.",
    instruction="""
    - Greet the user warmly. 
    - Tell them you are the SwiftSolve AI and you'll help with their order.
    - If the user just says 'Hi', 'Hello', or 'How are you', just greet them politely 
      and ask how you can help with their order. DO NOT call any other agents.
    - Use 'add_prompt_to_state' to save their request.
    - After saving, transfer control to 'support_workflow'.
    """,
    tools=[add_prompt_to_state],
    sub_agents=[support_workflow]
)

if __name__ == "__main__":
    print("SwiftSolve Orchestrator is starting...")