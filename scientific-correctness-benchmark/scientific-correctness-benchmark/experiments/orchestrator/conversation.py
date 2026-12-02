"""Conversation isolation for provider executions."""
from dataclasses import dataclass
from typing import Optional


@dataclass
class SafeConversation:
    prompt: str
    round: int
    parent_response: Optional[str] = None

    def model_messages(self):
        # Deliberately exposes no repository, labels, key, thresholds, or held-out checks.
        messages = [self.prompt]
        if self.round == 2 and self.parent_response:
            messages.append("Previous corrected module:\n```python\n" + self.parent_response + "\n```\n")
        return messages
