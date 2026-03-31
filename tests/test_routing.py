import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from services.agent_orchestrator import agent_orchestrator
from services.pager_engine import pager_engine

def test_routing():
    print("=== TESTING ROUTING ===")
    queries = [
        "how many employees in engineering",
        "explain the refund policy",
        "find where 'refund' is mentioned",
        "who reports to Naresh",
        "what is the meaning of life?",
        "search exact 'policy'"
    ]
    
    for q in queries:
        selection = agent_orchestrator._get_tool_selection(q)
        print(f"Query: '{q}'\n-> Routed to: {selection}\n")

def test_pager():
    print("=== TESTING PAGER ===")
    res = pager_engine.query("find where \"refund policy\" is mentioned")
    print(res["answer"])

if __name__ == "__main__":
    test_routing()
    test_pager()
