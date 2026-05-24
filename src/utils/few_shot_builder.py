"""
Few-shot learning prompt builder for Octave AI Agent.

Formats retrieved RAG cases into structured few-shot examples
that can be injected into LLM system prompts.
"""

from typing import Dict, List

from .logger import logger


class FewShotBuilder:
    """
    Builds few-shot demonstration blocks from retrieved cases.
    Produces text that can be appended to LLM prompts.
    """

    def __init__(
        self,
        max_examples: int = 3,
        max_code_length: int = 300,
        include_similarity: bool = False,
    ):
        self.max_examples = max_examples
        self.max_code_length = max_code_length
        self.include_similarity = include_similarity

    def build_for_fix(
        self,
        cases: List[Dict],
        current_error: str,
        current_code: str,
    ) -> str:
        if not cases:
            return ""

        # 修复 prompt 先给历史案例，再给当前错误，模型更容易照着模式改。
        sections = []
        sections.append(
            "=== FEW-SHOT EXAMPLES: Similar Error-Fix Cases ===\n"
            "Below are historical examples of similar errors and their fixes. "
            "Use these as reference to fix the current code.\n"
        )

        for i, case in enumerate(cases[: self.max_examples], 1):
            # 只取前 max_examples 个，避免 few-shot 过长。
            section = self._format_fix_example(i, case)
            sections.append(section)

        sections.append(
            f"=== CURRENT TASK ===\n"
            f"Error: {current_error}\n"
            f"Code to fix:\n"
            f"```octave\n"
            f"{self._truncate(current_code)}\n"
            f"```\n"
            f"Fix the code above following the patterns from the examples.\n"
            f"Return ONLY the corrected code.\n"
        )

        result = "\n".join(sections)
        logger.info(
            f"Built few-shot prompt with {len(cases[:self.max_examples])} examples "
            f"({len(result)} chars)"
        )
        return result

    def build_for_generation(
        self,
        cases: List[Dict],
        prompt: str,
    ) -> str:
        if not cases:
            return ""

        # 生成 prompt 用成功案例做参考，重点是建模方式和输出格式。
        sections = []
        sections.append(
            "=== FEW-SHOT EXAMPLES: Code Generation Reference ===\n"
            "Below are examples of successful code generation for similar tasks. "
            "Follow the coding patterns and best practices shown.\n"
        )

        for i, case in enumerate(cases[: self.max_examples], 1):
            section = self._format_generation_example(i, case)
            sections.append(section)

        sections.append(
            f"=== CURRENT TASK ===\n"
            f"Task: {prompt}\n"
            f"Generate Octave code following the patterns from the examples.\n"
            f"Return ONLY the code.\n"
        )

        result = "\n".join(sections)
        logger.info(
            f"Built few-shot generation prompt with {len(cases[:self.max_examples])} examples"
        )
        return result

    def _format_fix_example(self, idx: int, case: Dict) -> str:
        error = case.get("error_message", "Unknown error")
        original = self._truncate(case.get("original_code", ""))
        fixed = self._truncate(case.get("fixed_code", ""))
        similarity = case.get("similarity_score")

        header = f"--- Example {idx}"
        if similarity is not None and self.include_similarity:
            # 相似度默认不展示，需要调试检索质量时再打开。
            header += f" (similarity: {similarity:.3f})"

        return (
            f"{header}\n"
            f"Error: {error}\n"
            f"Original code:\n"
            f"```octave\n"
            f"{original}\n"
            f"```\n"
            f"Fixed code:\n"
            f"```octave\n"
            f"{fixed}\n"
            f"```\n"
        )

    def _format_generation_example(self, idx: int, case: Dict) -> str:
        prompt_text = case.get("prompt", "Unknown task")
        code = self._truncate(case.get("fixed_code", case.get("original_code", "")))

        header = f"--- Example {idx}"
        similarity = case.get("similarity_score")
        if similarity is not None and self.include_similarity:
            header += f" (similarity: {similarity:.3f})"

        return (
            f"{header}\n"
            f"Task: {prompt_text}\n"
            f"Code:\n"
            f"```octave\n"
            f"{code}\n"
            f"```\n"
        )

    def _truncate(self, text: str) -> str:
        if len(text) <= self.max_code_length:
            return text
        # 截断只影响提示词展示，不改原始 case 数据。
        return text[:self.max_code_length] + "\n... [truncated]"

    def estimate_token_count(self, text: str) -> int:
        return len(text) // 4
