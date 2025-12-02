from __future__ import annotations

from pathlib import Path

import tiktoken

from experiments.auto_semantic_hybrid import AutoSemanticHybrid
from base import ExperimentMetadata
from agent.models import ChatMessage, FileSummaryRequest, FileSummaryResult
from agent.tools import FileTool


class CompressedAgent:
    """
    Agent that compresses multi-turn chat history using AutoSemanticHybrid.
    
    Takes a list of chat messages and compresses the conversation history
    while preserving the structure of the conversation.
    """
    
    def __init__(self, file_tool: FileTool | None = None) -> None:
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        metadata = ExperimentMetadata(
            name="compressed_agent",
            description="Compresses multi-turn chat history",
            source_path=Path("."),  # Not used for agent compression, but required
        )
        self.compressor = AutoSemanticHybrid(metadata)
        self.file_tool = file_tool
    
    def _messages_to_text(self, messages: list[ChatMessage]) -> str:
        """Convert list of chat messages to a single text string."""
        parts = []
        for msg in messages:
            parts.append(f"{msg.role.upper()}: {msg.content}")
        return "\n\n".join(parts)
    
    def _text_to_messages(self, text: str, original_messages: list[ChatMessage]) -> list[ChatMessage]:
        """Convert compressed text back to message format, preserving roles."""
        lines = text.split("\n\n")
        messages = []
        
        for line in lines:
            if ":" in line:
                role_part, content = line.split(":", 1)
                role = role_part.strip().lower()
                if role in ["user", "assistant", "system"]:
                    messages.append(ChatMessage(role=role, content=content.strip()))
        
        if not messages and original_messages:
            messages = [ChatMessage(role=original_messages[0].role, content=text)]
        
        return messages if messages else original_messages
    
    def compress_chat(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        """
        Compress a multi-turn chat history.
        
        Args:
            messages: List of chat messages with role and content
            
        Returns:
            Compressed list of chat messages
        """
        if not messages:
            return messages
        
        original_text = self._messages_to_text(messages)
        compressed_text = self.compressor.compress(original_text)
        
        return self._text_to_messages(compressed_text, messages)
    
    def get_compression_stats(
        self, 
        original_messages: list[ChatMessage], 
        compressed_messages: list[ChatMessage]
    ) -> dict[str, int | float]:
        """Calculate compression statistics for chat messages."""
        original_text = self._messages_to_text(original_messages)
        compressed_text = self._messages_to_text(compressed_messages)
        
        original_tokens = len(self.tokenizer.encode(original_text, disallowed_special=()))
        compressed_tokens = len(self.tokenizer.encode(compressed_text, disallowed_special=()))
        tokens_saved = max(original_tokens - compressed_tokens, 0)
        compression_ratio = (
            compressed_tokens / original_tokens if original_tokens else 0.0
        )
        
        return {
            "original_tokens": original_tokens,
            "compressed_tokens": compressed_tokens,
            "tokens_saved": tokens_saved,
            "compression_ratio": round(compression_ratio, 4),
            "original_messages": len(original_messages),
            "compressed_messages": len(compressed_messages),
        }

    def summarize_file(self, request: FileSummaryRequest) -> FileSummaryResult:
        """Summarize a data file by applying the compression pipeline."""
        if not self.file_tool:
            raise RuntimeError("File tool is not configured for CompressedAgent.")
        original_text = self.file_tool.read(request.relative_path)
        summary_text = self.compressor.compress(original_text)
        return self.file_tool.build_summary(
            request=request,
            original_text=original_text,
            summary_text=summary_text,
        )

