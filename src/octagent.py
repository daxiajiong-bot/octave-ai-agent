"""
Main agent implementation for the Octave AI Agent.
Optimized for small local models (phi:mini, ~2GB).
"""

from typing import List, Optional, Callable, Dict
from .octengine import OctaveEngine
from .llm import LLMInterface
from .utils.logger import logger, LogLevel
from .utils.error_learner import ErrorLearner
from .utils.local_task_templates import build_local_template


# For phi:mini: keep total context under ~1500 tokens.
# Each message averages ~200 tokens, so 4 messages is a safe ceiling.
MAX_HISTORY_MESSAGES = 4
MAX_FIX_RETRIES = 2


class OctaveAIAgent:
    """
    AI-powered agent for GNU Octave code generation and execution.
    Optimized for small local models (phi:mini) with context management
    and automatic retry/fix loops.
    """

    def __init__(
        self,
        octave_startup: bool = True,
        verbose: bool = False,
        model: str = None,
        base_url: str = None,
        enable_rag: bool = True,
        rag_max_examples: int = None,
        rag_similarity_threshold: float = 0.1,
        rag_case_store_path: str = None,
        rag_read_only: bool = False,
        disable_local_templates: bool = False,
    ):
        logger.debug(
            f"Initializing OctaveAIAgent "
            f"(octave_startup={octave_startup}, verbose={verbose}, model={model}, enable_rag={enable_rag})"
        )
        # 这些字段就是 agent 的运行态：对话、当前代码、校验结果、执行结果。
        self.conversation_history: List[Dict[str, str]] = []
        self.octave_code = ""
        self.syntax_results: List[str] = []
        self.simulation_results: Dict = {}
        self.verbose = verbose
        self.enable_rag = enable_rag
        self.disable_local_templates = disable_local_templates
        # 最近一次用户原始任务会写入 RAG 案例，方便以后按任务找相似修复。
        self._last_prompt = ""
        # 先缓存修复案例，只有真正跑通后才学习，避免把坏答案存进知识库。
        self._pending_fix_cases: List[Dict[str, str]] = []

        if verbose:
            logger.set_level(LogLevel.DEBUG.value)

        # --- LLM ---
        try:
            self.llm = LLMInterface(model=model, base_url=base_url)
            logger.success("LLM interface initialized")
        except Exception as e:
            logger.critical(f"Failed to initialize LLM interface: {e}")
            raise

        # --- RAG 示例数量自适应 ---
        if rag_max_examples is None:
            # 本地模型上下文小，少塞几个例子；云端模型可以多给一点参考。
            rag_max_examples = 2 if self.llm.is_local else 3
            logger.info(
                f"RAG max examples auto-set to {rag_max_examples} "
                f"({'local' if self.llm.is_local else 'cloud'} model)"
            )

        # --- Octave engine ---
        try:
            # Octave 引擎可以启动失败，失败时仍保留“只生成代码”的能力。
            self.octave = OctaveEngine(startup=octave_startup)
            if self.octave.is_available:
                logger.success("Octave engine initialized")
            else:
                logger.warning("Octave engine not available — code-only mode")
        except Exception as e:
            logger.error(f"Failed to initialize Octave engine: {e}")

        # --- Error learner ---
        try:
            # ErrorLearner 同时负责传统 error_history 和 RAG case store。
            self.error_learner = ErrorLearner(
                enable_rag=enable_rag,
                rag_max_examples=rag_max_examples,
                rag_similarity_threshold=rag_similarity_threshold,
                rag_case_store_path=rag_case_store_path,
                rag_read_only=rag_read_only,
            )
            logger.success("Error learning system initialized")
        except Exception as e:
            logger.error(f"Failed to initialize error learning system: {e}")
            self.error_learner = None

    # ------------------------------------------------------------------
    # Context management
    # ------------------------------------------------------------------

    def add_message(self, role: str, content: str) -> None:
        """
        Add a message to conversation history with automatic trimming.

        For small local models (phi:mini), history is capped at MAX_HISTORY_MESSAGES
        to prevent context overflow. The most recent messages are kept.
        For cloud models, history is kept intact to leverage their larger context windows.
        """
        self.conversation_history.append({"role": role, "content": content})

        # Trim oldest messages only for local models to prevent context overflow
        if self.llm.is_local and len(self.conversation_history) > MAX_HISTORY_MESSAGES:
            # 小模型只保留最近几条，不然提示词很容易被历史挤爆。
            excess = len(self.conversation_history) - MAX_HISTORY_MESSAGES
            self.conversation_history = self.conversation_history[excess:]
            logger.debug(
                f"History trimmed to {MAX_HISTORY_MESSAGES} messages for local model "
                f"(dropped {excess} oldest)"
            )
        elif not self.llm.is_local and len(self.conversation_history) > 20:  # Limit for cloud models to avoid excessive context
            # For cloud models, keep last 20 messages (10 rounds)
            # 云端也做一个软上限，防止长会话越来越贵、越来越慢。
            self.conversation_history = self.conversation_history[-20:]
            logger.debug(
                f"History trimmed to 20 messages for cloud model "
                f"(kept most recent)"
            )

    def clear_history(self) -> None:
        """Reset conversation history. Call between unrelated tasks."""
        self.conversation_history.clear()
        logger.debug("Conversation history cleared")

    # ------------------------------------------------------------------
    # Code generation
    # ------------------------------------------------------------------

    def generate_octave_code(
        self,
        prompt: str,
        progress_callback: Optional[Callable[[int], None]] = None,
    ) -> str:
        """
        Generate Octave code from a natural-language prompt.

        For local models, conversation history is intentionally omitted
        to stay within the context budget.

        Returns:
            Generated Octave code, or an empty string on failure.
        """
        logger.info("Generating Octave code from prompt")
        self._last_prompt = prompt

        if self.llm.is_local and not self.enable_rag and not self.disable_local_templates:
            # RAG 关掉时，本地小模型先试确定性模板，常见题目能更稳。
            template_code = build_local_template(prompt)
            if template_code:
                self.octave_code = template_code
                logger.info("Using local deterministic template fallback")
                logger.success(f"Code generation complete ({len(self.octave_code)} chars)")
                return self.octave_code

        few_shot_examples = []
        if self.error_learner and self.error_learner.rag:
            # 生成代码前先找相似成功案例，给模型一点“怎么写”的参照。
            few_shot_examples = self.error_learner.rag.retrieve_generation(prompt)
            logger.info(f"RAG retrieved {len(few_shot_examples)} examples for generation")

        # Pass history only for cloud models — local models have tiny contexts.
        history = (
            None if self.llm.is_local else self.conversation_history
        )

        code = self.llm.generate_code(
            prompt,
            conversation_history=history,
            progress_callback=progress_callback,
            few_shot_examples=few_shot_examples if few_shot_examples else None,
        )

        if code and not self._looks_like_code(code):
            # 小模型偶尔会讲思路不写代码，这里再用更硬的提示词补一次。
            logger.warning("Model returned prose instead of code — retrying")
            code = self._retry_generation(prompt)

        self.octave_code = code or ""
        logger.success(f"Code generation complete ({len(self.octave_code)} chars)")
        return self.octave_code

    @staticmethod
    def _looks_like_code(text: str) -> bool:
        """
        Heuristic: does the text contain Octave syntax?
        Checks for assignment, function definitions, or comments.
        """
        markers = ("=", "function ", "end", "for ", "while ", "if ", "% ")
        return any(m in text for m in markers)

    def _retry_generation(self, prompt: str) -> str:
        """
        One-shot retry with a stripped-down prompt for small models.
        Used when the first attempt returns prose instead of code.
        """
        logger.debug("Retrying generation with minimal prompt")
        minimal_prompt = (
            f"Output Octave code only. No explanation. Task: {prompt[:300]}"
        )
        return self.llm.generate_code(
            minimal_prompt,
            conversation_history=None,  # No history on retry
        )

    # ------------------------------------------------------------------
    # Syntax validation
    # ------------------------------------------------------------------

    def validate_syntax(self) -> List[str]:
        """
        Validate current code syntax via the Octave engine.

        Returns:
            List of issue strings, or empty list if code is clean.
        """
        logger.info("Validating Octave code syntax")
        self.syntax_results = self.octave.validate_code(self.octave_code)

        clean = not self.syntax_results or self.syntax_results == ["No issues found."]
        if clean:
            logger.success("Validation passed — no syntax errors")
            self.syntax_results = []
        else:
            logger.warning(f"Validation found {len(self.syntax_results)} issues")

        return self.syntax_results

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def execute_simulation(
        self,
        progress_callback: Optional[Callable[[int], None]] = None,
        auto_fix: bool = True,
    ) -> str:
        """
        Execute the current Octave code.

        Args:
            progress_callback: Optional progress reporter.
            auto_fix: If True, attempt LLM-based repair on failure
                      (up to MAX_FIX_RETRIES times). Recommended for
                      small models that produce imperfect code more often.

        Returns:
            Human-readable result string.
        """
        logger.debug("Executing Octave simulation")

        result, self.simulation_results = self.octave.execute_code(
            self.octave_code, progress_callback=progress_callback
        )

        if self.simulation_results.get("success"):
            figure_path = self.simulation_results.get("figure")
            if figure_path:
                logger.info(f"Figure saved to: {figure_path}")
            self._learn_successful_generation()
            # 只有执行成功后，之前积压的修复案例才算“可信”。
            self._learn_from_verified_fixes()
            return result

        # Execution failed — optionally enter the fix loop.
        error = self.simulation_results.get("error", "Unknown error")
        logger.error(f"Simulation failed: {error}")

        if not auto_fix:
            return result

        return self._fix_and_retry(error, progress_callback)

    def _fix_and_retry(
        self,
        initial_error: str,
        progress_callback: Optional[Callable[[int], None]] = None,
    ) -> str:
        """
        Attempt to fix failing code and re-execute, up to MAX_FIX_RETRIES times.
        Each round feeds the new error back into the LLM.
        """
        for attempt in range(1, MAX_FIX_RETRIES + 1):
            logger.info(f"Auto-fix attempt {attempt}/{MAX_FIX_RETRIES}")

            # 每轮都用最新执行错误，避免一直修第一轮的旧问题。
            error_msg = self.simulation_results.get("error", initial_error)
            self.fix_code_with_llm([error_msg], progress_callback=progress_callback)

            result, self.simulation_results = self.octave.execute_code(
                self.octave_code, progress_callback=progress_callback
            )

            if self.simulation_results.get("success"):
                logger.success(f"Code fixed and executed successfully on attempt {attempt}")
                self._learn_successful_generation()
                self._learn_from_verified_fixes()
                return result

            logger.warning(f"Fix attempt {attempt} did not resolve the error")

        logger.error("All auto-fix attempts exhausted")
        return result

    # ------------------------------------------------------------------
    # LLM-based code fixing
    # ------------------------------------------------------------------

    def fix_code_with_llm(
        self,
        error_messages: List[str],
        progress_callback: Optional[Callable[[int], None]] = None,
    ) -> str:
        """
        Use the LLM to fix errors in the current Octave code.

        Args:
            error_messages: Runtime or validation errors to fix.
            progress_callback: Optional progress reporter.

        Returns:
            Fixed Octave code (self.octave_code is also updated in place).
        """
        if not error_messages:
            logger.info("No errors to fix")
            return self.octave_code

        logger.info(f"Fixing {len(error_messages)} error(s) with LLM")
        original_code = self.octave_code

        few_shot_examples = []
        if self.error_learner and self.error_learner.rag:
            # 修复时按错误和当前代码一起检索，例子比纯文本错误更贴近。
            for err in error_messages:
                cases = self.error_learner.retrieve_similar_cases(err, self.octave_code)
                few_shot_examples.extend(cases)
            logger.info(f"RAG retrieved {len(few_shot_examples)} examples for fixing")

        self.octave_code = self.llm.fix_code(
            self.octave_code,
            error_messages,
            progress_callback=progress_callback,
            few_shot_examples=few_shot_examples if few_shot_examples else None,
        )

        code_changed = self.octave_code != original_code

        if code_changed:
            # 这里先不写入学习库，等下一次执行成功再确认这次修复真的有效。
            for error in error_messages:
                self._pending_fix_cases.append(
                    {
                        "error": error,
                        "original_code": original_code,
                        "fixed_code": self.octave_code,
                        "prompt": self._last_prompt,
                    }
                )
            logger.debug(
                f"Queued {len(error_messages)} fix case(s) for verified learning"
            )

        if code_changed:
            logger.success("Code updated by LLM fix")
        else:
            logger.info("LLM fix produced no changes")

        return self.octave_code

    def _learn_from_verified_fixes(self) -> None:
        """
        Store pending fix cases only after a later Octave execution succeeds.

        This keeps the RAG store from learning unverified LLM edits that may
        still fail at runtime.
        """
        if not self.error_learner or not self._pending_fix_cases:
            return

        # 一旦进到这里，说明刚刚已经成功执行过，可以批量落库。
        verified_cases = self._pending_fix_cases
        self._pending_fix_cases = []
        learned_count = 0

        for case in verified_cases:
            if self.error_learner.learn_from_error(
                case["error"],
                case["fixed_code"],
                case["original_code"],
                case.get("prompt", ""),
                verified_success=True,
                execution_passed=True,
            ):
                learned_count += 1

        if learned_count:
            logger.info(f"Error learner stored {learned_count} verified fix case(s)")

    def _learn_successful_generation(self) -> None:
        """Store a verified successful prompt/code pair as a generation case."""
        if not self.error_learner or not self._last_prompt or not self.octave_code:
            return
        if self.error_learner.learn_generation_case(self._last_prompt, self.octave_code):
            logger.info("Error learner stored verified generation case")

    # ------------------------------------------------------------------
    # Convenience: full pipeline
    # ------------------------------------------------------------------

    def run(
        self,
        prompt: str,
        progress_callback: Optional[Callable[[int], None]] = None,
    ) -> Dict:
        """
        Full pipeline: generate → validate → fix syntax → execute.

        Returns a summary dict with keys: code, syntax_issues, result, success.
        Useful for simple CLI or UI callers that don't need fine-grained control.
        """
        self.generate_octave_code(prompt, progress_callback=progress_callback)

        syntax_issues = self.validate_syntax()
        if syntax_issues:
            # 先修语法再执行，减少把明显语法错带进运行阶段。
            logger.info("Syntax issues found — attempting fix before execution")
            self.fix_code_with_llm(syntax_issues, progress_callback=progress_callback)

        result = self.execute_simulation(
            progress_callback=progress_callback, auto_fix=True
        )

        return {
            "code": self.octave_code,
            "syntax_issues": syntax_issues,
            "result": result,
            "success": self.simulation_results.get("success", False),
        }

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def optimize_code(
        self,
        progress_callback: Optional[Callable[[int], None]] = None,
    ) -> str:
        """
        Optimize the current Octave code for performance and readability.
        Only available for cloud models.

        Args:
            progress_callback: Optional progress reporter.

        Returns:
            Optimized Octave code with explanations.
        """
        if not self.octave_code:
            logger.warning("No code to optimize")
            return ""

        logger.info("Optimizing Octave code")
        if self.verbose:
            print("Optimizing Octave code...")

        optimized_result = self.llm.optimize_code(
            self.octave_code,
            progress_callback=progress_callback
        )

        return optimized_result

    def generate_documentation(
        self,
        progress_callback: Optional[Callable[[int], None]] = None,
    ) -> str:
        """
        Generate comprehensive documentation for the current Octave code.
        Only available for cloud models.

        Args:
            progress_callback: Optional progress reporter.

        Returns:
            Documentation for the code.
        """
        if not self.octave_code:
            logger.warning("No code to document")
            return ""

        logger.info("Generating documentation for Octave code")
        if self.verbose:
            print("Generating documentation...")

        documentation = self.llm.generate_documentation(
            self.octave_code,
            progress_callback=progress_callback
        )

        return documentation

    def __del__(self):
        """Shut down the Octave engine on garbage collection."""
        logger.debug("OctaveAIAgent destroyed — shutting down Octave engine")
        if hasattr(self, "octave"):
            self.octave.shutdown()
