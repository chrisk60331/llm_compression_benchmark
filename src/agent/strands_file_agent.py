from __future__ import annotations

from pathlib import Path

from strands import Agent
from strands_tools import editor, file_read, file_write

from agent.models import FileSummaryRequest, FileSummaryResult
from agent.tools import FileTool

FILE_SYSTEM_PROMPT = """You are a file operations specialist. You help users read,
write, search, and modify files. Focus on providing clear information about file
operations and always confirm when files have been modified.

Key Capabilities:
1. Read files with various options (full content, line ranges, search)
2. Create and write to files
3. Edit existing files with precision
4. Report file information and statistics

Always specify the full file path in your responses for clarity.
"""


class StrandsFileAgent:
    """Wrapper that instantiates the official Strands file-operations agent."""

    def __init__(self, root_dir: Path | str) -> None:
        self.root_dir = Path(root_dir).resolve()
        if not self.root_dir.exists():
            raise FileNotFoundError(f"Root directory does not exist: {self.root_dir}")
        self.file_tool = FileTool(self.root_dir)
        scoped_prompt = (
            FILE_SYSTEM_PROMPT
            + "\n\n"
            + f"Operate strictly within {self.root_dir}. Reject requests touching other paths."
        )
        self.agent = Agent(system_prompt=scoped_prompt, tools=[file_read, file_write, editor])

    def summarize_file(self, request: FileSummaryRequest) -> FileSummaryResult:
        """Use the Strands agent to summarize a file under the configured root."""
        absolute_path = (self.root_dir / request.relative_path).resolve()
        if self.root_dir not in absolute_path.parents:
            raise ValueError(f"Requested path {absolute_path} escapes root {self.root_dir}")

        prompt = (
            "Read the target file using the file_read tool and provide a concise summary.\n\n"
            f"File: {absolute_path}\n"
            f"Instructions: Summarize the file content in at most {request.max_sentences} sentences. "
            "Highlight key factual points and avoid speculation.\n"
            "If you edit anything, explicitly call out the change."
        )

        response = self.agent(prompt)
        summary_text = str(response).strip()

        original_text = self.file_tool.read(request.relative_path)
        if not summary_text:
            raise RuntimeError(f"Strands agent returned an empty summary for {absolute_path}")

        return self.file_tool.build_summary(
            request=request,
            original_text=original_text,
            summary_text=summary_text,
        )

