import collections
import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)

class ConversationMemory:
    """
    Manages a simple, rolling conversation history for context-aware reasoning.
    Stores the last N interactions (user query, tool used, response summary).
    """
    def __init__(self, limit: int = 5):
        logger.debug("Memory Initialized with limit=%d.", limit)
        self.limit = limit
        self.history = collections.deque(maxlen=limit)

    def add_interaction(self, query: str, response: str, tool: str, cypher: Optional[str] = None):
        """Adds a new interaction to the history."""
        summary = response[:200] + "..." if len(response) > 200 else response
        logger.info("Memory: Recording interaction (Tool: %s, Query: '%s')", tool, query)
        self.history.append({
            "query": query,
            "response_summary": summary,
            "tool": tool,
            "cypher": cypher
        })
        logger.debug("Active history size: %d/%d", len(self.history), self.limit)

    def get_context(self) -> str:
        """Returns the formatted conversation history for prompt injection."""
        if not self.history:
            logger.debug("History is empty. Returning default context.")
            return "No previous context."
        
        logger.debug("Formatting conversation history for agent context.")
        context_lines = []
        for i, entry in enumerate(self.history):
            line = f"Interaction {i+1}:\n- User: {entry['query']}\n- Tool: {entry['tool']}\n- AI Answer: {entry['response_summary']}"
            if entry['cypher']:
                line += f"\n- Cypher Used: {entry['cypher']}"
            context_lines.append(line)
        
        context_str = "\n\n".join(context_lines)
        logger.debug("Formatted context length: %d chars", len(context_str))
        return context_str

    def clear(self):
        """Wipes the memory."""
        logger.info("Memory: Clearing all short-term context.")
        self.history.clear()

# Global singleton for easy access across services
memory = ConversationMemory(limit=5)
