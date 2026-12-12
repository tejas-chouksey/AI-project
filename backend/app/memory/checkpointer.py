"""Conversation state checkpointing using LangGraph InMemorySaver."""

from langgraph.checkpoint.memory import InMemorySaver


def create_checkpointer() -> InMemorySaver:
    """Create a thread-scoped in-memory checkpointer for conversation history."""
    return InMemorySaver()
