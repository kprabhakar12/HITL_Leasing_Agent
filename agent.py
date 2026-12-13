# agent.py
import os
import operator
from typing import Annotated, Dict, Any, List
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_openai import ChatOpenAI

# 1. Define the Shared State
class LeaseState(TypedDict):
    tenant_id: str
    current_rent: float
    market_yield_rent: float
    tenant_risk_score: str  # "Low", "Medium", "High"
    agent_outputs: Annotated[List[Dict[str, Any]], operator.add]
    final_proposal: Dict[str, Any]
    approval_status: str  # "Pending", "Approved", "Rejected", "Auto-Approved"
    manager_notes: str
    messages: Annotated[list, add_messages]
    
# Initialize LLM (Pulls automatically from standard environment variables)
llm = ChatOpenAI(model="gpt-4o", temperature=0)

# 2. Define Agent Nodes
def revenue_engine_agent(state: LeaseState) -> Dict[str, Any]:
    """Simulates querying RealPage YieldStar data and evaluating market trends."""
    tenant_id = state["tenant_id"]
    current_rent = state["current_rent"]

    # Mocking data fetch that an LLM tool or API call would perform
    market_yield_rent = round(current_rent * 1.065, 2) # 6.5% market lift

    prompt = f"Analyze market conditions for Tenant {tenant_id}. Current rent is ${current_rent}. Market algorithmic rent recommends ${market_yield_rent}."
    response = llm.invoke([HumanMessage(content=prompt)])

    return {
        "market_yield_rent": market_yield_rent,
        "agent_outputs": [{"agent": "RevenueEngine", "output": response.content}],
        "messages": [AIMessage(content=f"Revenue Engine calculated target rent: ${market_yield_rent}")]
    }

def tenant_audit_agent(state: LeaseState) -> Dict[str, Any]:
    """Evaluates tenant ledger history, maintenance history, and risk metrics."""
    # Simulation logic based on mock tenant profiles
    if state["tenant_id"] == "T-101":
        risk = "Low"
        summary = "Paid on time for 24 months. 1 minor maintenance request."
    else:
        risk = "High"
        summary = "3 late payments in the last 6 months. High friction profile."

    prompt = f"Assess tenant risk profile based on this summary: {summary}. Classify downstream strategy."
    response = llm.invoke([HumanMessage(content=prompt)])

    return {
        "tenant_risk_score": risk,
        "agent_outputs": [{"agent": "TenantAudit", "output": response.content}],
        "messages": [AIMessage(content=f"Tenant Risk assessed as {risk}. Context: {summary}")]
    }

def negotiation_agent(state: LeaseState) -> Dict[str, Any]:
    """Synthesizes risk scores and revenue data to create an optimized lease bundle."""
    risk = state["tenant_risk_score"]
    target_rent = state["market_yield_rent"]
    current_rent = state["current_rent"]

    prompt = (
        f"Generate a lease renewal proposal configuration. "
        f"Current Rent: ${current_rent}. Target Market Rent: ${target_rent}. "
        f"Tenant Risk Profile: {risk}. Optimize for yield if risk is low, "
        f"or mitigate occupancy loss if risk is high."
    )
    response = llm.invoke([HumanMessage(content=prompt)])

     # Simulate a negotiation strategy that grants a deep discount for low-risk tenants
    if risk == "Low":
        offered_rent = round(target_rent - 120.00, 2)  # Generates a $120 variance (Exceeds $100 threshold)
        concession = "Waived pet fees"
    else:
        offered_rent = target_rent
        concession = "None"

    return {
        "final_proposal": {
            "offered_rent": offered_rent,
            "concession_package": concession,
            "rationale": response.content
        },
        "approval_status": "Pending",
        "messages": [AIMessage(content=f"Negotiated Rent: ${offered_rent}")]
    }

# 3. New Human-in-the-Loop Node & Routing Logic
def check_threshold_routing(state: LeaseState) -> str :
    """Conditional router measuring revenue variance against guardrails."""
    target = state["market_yield_rent"]
    offered = state["final_proposal"]["offered_rent"]
    variance = target - offered
    # Route to human manager if variance drops more than $100
    if variance > 100.00:
        return "HumanManagerApproval"
    else:
        return "finalizeLease"

def human_manager_approval_node(state: LeaseState) -> Dict[str, Any]:
    """
    This node acts as a landing pad for human interaction. 
    The graph will execute up to this point and pause for input.
    """
    # State update when human manager overrides or submits input
    return {
        "messages": [AIMessage(content=f"Manager finalized decision. Status updated.")]
    }

def finalize_lease_node(state: LeaseState) -> Dict[str, Any]:
    """Executes the contract publishing or automatically marks as approved."""
    status = state.get("approval_status")
    if status == "Pending":
        return {
            "approval_status": "Auto-Approved",
            "messages": [AIMessage(content=f"Lease automatically approved.")]
        }
    else:
        return {
            "approval_status": status,
            "messages": [AIMessage(content=f"Lease lifecycle finalized with status: {status}")]
        }


# 4. Build the LangGraph Compilation with Persistent Memory
workflow = StateGraph(LeaseState)

# Add processing nodes
workflow.add_node("RevenueEngine", revenue_engine_agent)
workflow.add_node("TenantAudit", tenant_audit_agent)
workflow.add_node("NegotiationEngine", negotiation_agent)
workflow.add_node("HumanManagerApproval", human_manager_approval_node)
workflow.add_node("finalizeLease", finalize_lease_node)

# Execution branching from Start
workflow.add_edge(START, "RevenueEngine")
workflow.add_edge("RevenueEngine", "TenantAudit") # Sequenced
workflow.add_edge("TenantAudit", "NegotiationEngine")

# Apply conditional routing after the proposal generation
workflow.add_conditional_edges(
    "NegotiationEngine",
    check_threshold_routing,
    {
        "HumanManagerApproval": "HumanManagerApproval",
        "finalizeLease": "finalizeLease"
    }
)
workflow.add_edge("HumanManagerApproval", "finalizeLease")
workflow.add_edge("finalizeLease", END)

# Compile the Graph
graph = workflow.compile(interrupt_before=["HumanManagerApproval"])
