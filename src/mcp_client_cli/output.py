from langchain_core.messages import BaseMessage, AIMessage, AIMessageChunk, ToolMessage
from rich.console import Console, ConsoleDimensions
from rich.live import Live
from rich.markdown import Markdown

class OutputHandler:
    def __init__(self, text_only: bool = False, only_last_message: bool = False):
        self.console = Console()
        self.text_only = text_only
        self.only_last_message = only_last_message
        self.last_message = ""
        if self.text_only:
            self.md = ""
        else:
            self.md = "Thinking...\n"
        self._live = None

    def start(self):
        if not self.text_only and not self.only_last_message:
            self._live = Live(
                Markdown(self.md), 
                vertical_overflow="visible", 
                screen=True,
                console=self.console
            )
            self._live.start()

    def update(self, chunk):
        mode, value = chunk
        if mode == "values" and value.get("messages"):
            message = value["messages"][-1]
            if isinstance(message, AIMessage) and not message.tool_calls:
                self.last_message = message.text
        if self.only_last_message:
            return
        if self.text_only:
            self._write_raw(self._parse_chunk(chunk))
        else:
            self.md = self._parse_chunk(chunk, self.md)
            if self._live is not None:
                partial_md = self._truncate_md_to_fit(self.md, self.console.size)
                self._live.update(Markdown(partial_md), refresh=True)

    def stop(self):
        if self._live is not None:
            self._live.stop()
            self._live = None

    def finish(self):
        self.stop()
        if self.only_last_message and self.last_message:
            if self.text_only:
                self._write_raw(self.last_message + "\n")
            else:
                self.console.print(Markdown(self.last_message))
        elif not self.text_only and not self.only_last_message:
            self.console.print(Markdown(self.md))

    def _write_raw(self, text: str) -> None:
        """Write text as is. Console.print would wrap lines, expand tabs and replace emoji codes."""
        try:
            self.console.file.write(text)
            self.console.file.flush()
        except BrokenPipeError:
            # The reader is gone, for example `llm --text-only ... | head`. Exit quietly, as Console.print does.
            self.console.on_broken_pipe()

    def _parse_chunk(self, chunk: any, md: str = "") -> str:
        """
        Parse the chunk of agent response.
        It will stream the response as it is received.
        """
        # If this is a message chunk
        if isinstance(chunk, tuple) and chunk[0] == "messages":
            message_chunk = chunk[1][0]  # Get the message content
            if isinstance(message_chunk, AIMessageChunk):
                if md == "Thinking...\n":
                    md = ""
                md += message_chunk.text
        elif isinstance(chunk, tuple) and chunk[0] == "values":
            message: BaseMessage = chunk[1]['messages'][-1]
            if isinstance(message, AIMessage) and message.tool_calls:
                md += "\n\n### Tool Calls:"
                for tc in message.tool_calls:
                    lines = [
                        f"  {tc.get('name', 'Tool')}",
                    ]
                    if tc.get("error"):
                        lines.append(f"```")
                        lines.append(f"Error: {tc.get('error')}")
                        lines.append("```")

                    lines.append("Args:")
                    lines.append("```")
                    args = tc.get("args")
                    if isinstance(args, str):
                        lines.append(f"{args}")
                    elif isinstance(args, dict):
                        for arg, value in args.items():
                            lines.append(f"{arg}: {value}")
                    lines.append("```\n")
                    md += "\n".join(lines)
            elif isinstance(message, ToolMessage) and message.status != "success":
                md += "Failed call with error:"
                md += f"\n\n{message.content}"
            md += "\n"
        return md

    def _truncate_md_to_fit(self, md: str, dimensions: ConsoleDimensions) -> str:
        """
        Truncate the markdown to fit the console size, with few line safety margin.
        """
        lines = md.splitlines()
        max_lines = dimensions.height - 3  # Safety margin
        fitted_lines = []
        current_height = 0
        code_block_count = 0

        for line in reversed(lines):
            # Calculate wrapped line height, rounding up for safety
            line_height = 1 + len(line) // dimensions.width

            if current_height + line_height > max_lines:
                # If we're breaking in the middle of code blocks, add closing ```
                if code_block_count % 2 == 1:
                    fitted_lines.insert(0, "```")
                break

            fitted_lines.insert(0, line)
            current_height += line_height

            # Track code block markers
            if line.strip() == "```":
                code_block_count += 1

        return '\n'.join(fitted_lines) if fitted_lines else ''
