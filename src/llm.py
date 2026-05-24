"""
LLM interface for the Octave AI Agent.

This module handles interactions with LLM APIs (DeepSeek, OpenAI-compatible) for code generation
and error correction.
"""

import os
import re
import pathlib
from typing import Dict, List, Optional, Callable

from openai import OpenAI
from dotenv import load_dotenv
from .utils.prompt_generator import generate_prompt
from .utils.logger import logger


DEFAULT_LOCAL_MAX_TOKENS = 1800
DEFAULT_LOCAL_RETRY_MAX_TOKENS = 1200
DEFAULT_CLOUD_MAX_TOKENS = 2000
DEFAULT_CLOUD_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_LOCAL_BASE_URL = "http://localhost:11434/v1"


def _env_first(*names: str) -> Optional[str]:
    """Return the first non-empty environment variable from names."""
    for name in names:
        value = os.getenv(name)
        if value and value.strip():
            return value.strip()
    return None


def _is_local_base_url(base_url: Optional[str]) -> bool:
    """Return whether a configured OpenAI-compatible URL points to local inference."""
    if not base_url:
        return False
    normalized = base_url.strip().rstrip("/")
    return normalized.startswith(
        (
            "http://localhost:11434",
            "http://127.0.0.1:11434",
            "http://localhost:8080",
            "http://127.0.0.1:8080",
        )
    )


def _cloud_base_url_from_env() -> str:
    """Read cloud base URL from env without accepting local legacy URLs."""
    base_url = _env_first("CLOUD_BASE_URL", "DASHSCOPE_BASE_URL")
    if base_url:
        return base_url
    legacy = _env_first("OPENAI_BASE_URL", "DEEPSEEK_BASE_URL")
    if legacy and not _is_local_base_url(legacy):
        return legacy
    return DEFAULT_CLOUD_BASE_URL


def _local_base_url_from_env() -> str:
    """Read local base URL from env without accepting cloud legacy URLs."""
    base_url = _env_first("LOCAL_BASE_URL", "OLLAMA_BASE_URL")
    if base_url:
        return base_url
    legacy = _env_first("OPENAI_BASE_URL")
    if _is_local_base_url(legacy):
        return legacy
    return DEFAULT_LOCAL_BASE_URL


class LLMInterface:
    """
    Interface to language models for Octave code generation and error correction.

    This class handles interactions with OpenAI-compatible APIs (DeepSeek, etc.).
    """

    def __init__(self, model: str = None, base_url: str = None):
        """
        Initialize the LLM interface.

        Args:
            model: The name of the model to use. If None, reads from OPENAI_MODEL env var.
            base_url: API base URL. If None, auto-detects based on model or reads from env.
        """
        # Load environment variables from project root .env file
        # Find .env file by traversing up from this module's location
        # 为了读取 API Key
        module_dir = pathlib.Path(__file__).resolve().parent
        self.project_root = module_dir.parent
        env_file = self.project_root / ".env"
        
        if env_file.exists():
            logger.debug(f"Loading .env from: {env_file}")
            load_dotenv(dotenv_path=env_file)
        else:
            logger.warning(f".env file not found at {env_file}")
            load_dotenv()  # Fallback to default behavior

        # Get model from parameter or environment variable
        # 如果代码调用时没指定模型，它会先看环境变量里有没有设置，如果没有，就默认使用 qwen3.0-plus
        if model is None:
            model = (
                _env_first("OPENAI_MODEL")
                or _env_first("CLOUD_DEFAULT_MODEL", "CLOUD_MODEL")
                or _env_first("LOCAL_DEFAULT_MODEL", "LOCAL_MODEL", "OLLAMA_MODEL")
                or "qwen3.5-plus"
            )
        
        logger.debug(f"Initializing LLMInterface with model: {model}")

        # Auto-detect base_url from model name if not provided
        if base_url is None:
            # Check if it's an Ollama model (contains ':' like 'phi3:mini')
            # 本地模型检测（Ollama），指向 localhost:11434，这是 Ollama 服务的默认端口。
            # 如果模型名里带冒号（如 phi3:mini），或者是特定的几个模型名，它就认为你要用本地运行的模型。
            if ':' in model or model in ['llama3.2:3b', 'llama3.2:1b', 'mistral:7b']:
                base_url = _local_base_url_from_env()
                logger.info(f"Ollama model detected, using base_url: {base_url}")
            else:
                # Use environment variable for cloud models
                # 云端模型检测（DeepSeek / DashScope）
                base_url = _cloud_base_url_from_env()
                logger.info(f"Cloud model detected, using base_url: {base_url}")
        
        base_url = base_url.strip() # 去除字符串首尾的空白字符。
        
        # Detect if using local model
        self.is_local = False
        local_base_urls = [
            "http://localhost:11434/v1",
            "http://127.0.0.1:11434/v1",
            "http://localhost:8080/v1",
            "http://127.0.0.1:8080/v1",
        ]

        for local_url in local_base_urls:
            if base_url.startswith(local_url.replace("/v1", "")): # 把地址末尾的 /v1 去掉，只检查前面的部分
                self.is_local = True    # 只要 base_url 是以这些本地地址开头的，就标记 self.is_local = True
                logger.info(f"Local model confirmed: {base_url}")
                break

        # 尝试从环境变量里找对应后端的 API key。
        if self.is_local:
            api_key = _env_first("LOCAL_API_KEY", "OLLAMA_API_KEY", "OPENAI_API_KEY")
        else:
            api_key = _env_first(
                "CLOUD_API_KEY",
                "DASHSCOPE_API_KEY",
                "OPENAI_API_KEY",
                "DEEPSEEK_API_KEY",
            )

        # For local models, use dummy key if not set
        if self.is_local and not api_key:
            # 就算你没填 API Key，它也不会报错，而是自动给你一个假密钥 "ollama"。
            # 因为本地跑模型（如 Ollama）通常不需要验证密钥，给个字符串就能通过 SDK 的检查。
            api_key = "ollama"
            logger.debug("Using dummy API key for local model")
        elif not api_key:
            # 如果没找到密钥，它就直接报错 raise ValueError，因为连云端必须得有真密钥。
            logger.warning("Cloud API key not found. Set CLOUD_API_KEY or OPENAI_API_KEY")
            raise ValueError("Cloud API key required. Set CLOUD_API_KEY or OPENAI_API_KEY in .env")

        # Initialize OpenAI-compatible client
        try:
            # 使用 OpenAI 库的标准接口，传入刚才确定的 api_key 和 base_url。
            self.client = OpenAI(api_key=api_key, base_url=base_url)
            logger.debug(f"LLM client initialized with base_url: {base_url}")
        except Exception as e:
            logger.error(f"Error initializing LLM client: {e}")
            raise

        self.model = model
        self.base_url = base_url
        self.local_max_tokens = self._env_int(
            "LOCAL_LLM_MAX_TOKENS", DEFAULT_LOCAL_MAX_TOKENS
        )
        self.local_retry_max_tokens = self._env_int(
            "LOCAL_LLM_RETRY_MAX_TOKENS", DEFAULT_LOCAL_RETRY_MAX_TOKENS
        )
        # 项目里的 skills 会被压缩成提示词附加规则，尽量不把完整文件塞进去。
        self.project_skill_guidance = self._load_project_skill_guidance()
        self.system_message = self._load_system_prompt()
        if self.project_skill_guidance:
            self.system_message = self.system_message + "\n\n" + self.project_skill_guidance
        logger.debug(
            f"System prompt loaded ({len(self.system_message)} characters)")
        if self.is_local:
            logger.info(
                f"Local generation token budget: {self.local_max_tokens} "
                f"(retry {self.local_retry_max_tokens})"
            )

    @staticmethod
    def _env_int(name: str, default: int) -> int:
        """Read a positive integer environment variable with a safe fallback."""
        raw = os.getenv(name)
        if not raw:
            return default
        try:
            value = int(raw)
        except ValueError:
            # 配错环境变量时不直接崩，回落到默认 token 预算。
            logger.warning(f"Invalid {name}={raw!r}; using {default}")
            return default
        return max(256, value)

    def _load_system_prompt(self) -> str:
        """
        Load system prompt from external file or generate default.

        Returns:
            The loaded system prompt as a string.
        """
        prompt_file = self.project_root / ".octave_ai_prompt"
        
        if prompt_file.exists():
            # 项目自带 prompt 优先，便于用户按自己的实验要求调整。
            logger.debug(f"Loading system prompt from {prompt_file}")
            base_prompt = prompt_file.read_text(encoding="utf-8")
        else:
            logger.info("System prompt file not found, generating default")
            # 如果文件不存在（比如用户第一次运行，或者误删了文件），它不会报错崩溃，
            # 而是调用 generate_prompt() 函数（在 utils/prompt_generator.py 中定义）自动生成一个标准的提示词文件，
            # 并保存到 .octave_ai_prompt。
            generate_prompt(str(prompt_file))
            logger.success(f"Default system prompt generated at {prompt_file}")
            base_prompt = prompt_file.read_text(encoding="utf-8")
        
        # For cloud models, add enhanced instructions
        if not self.is_local:
            enhanced_prompt = base_prompt + "\n\n" + """
        As an advanced AI assistant for GNU Octave programming, you have access to extensive knowledge and capabilities:
        
        1. **Advanced Code Generation**: Create efficient, well-structured Octave code with proper documentation
        2. **Performance Optimization**: Suggest optimizations for existing code
        3. **Error Analysis**: Provide detailed explanations of errors and comprehensive fixes
        4. **Best Practices**: Follow Octave coding best practices and conventions
        5. **Comprehensive Documentation**: Generate clear, detailed comments and documentation
        6. **Multi-step Problem Solving**: Break down complex tasks into manageable steps
        7. **Context Awareness**: Maintain context across multiple interactions
        
        When generating code:
        - Include clear comments explaining the purpose and logic
        - Use meaningful variable names and consistent naming conventions
        - Handle edge cases and error conditions
        - Optimize for performance when appropriate
        - Provide explanations for complex algorithms
        
        When fixing code:
        - Identify the root cause of errors
        - Provide detailed explanations of the fix
        - Suggest improvements beyond just fixing the immediate issue
        - Ensure the fix is compatible with Octave syntax and behavior
        """
            logger.debug("Using enhanced system prompt for cloud model")
            return enhanced_prompt
        else:
            # For local models, use the base prompt to keep context size manageable
            logger.debug("Using base system prompt for local model")
            return base_prompt

    def _load_project_skill_guidance(self) -> str:
        """Load compact project-local skill guidance from skills/*/SKILL.md."""
        if os.getenv("OCTAVE_AGENT_USE_PROJECT_SKILLS", "1").lower() in {"0", "false", "no"}:
            # 做消融实验时可以关掉项目 skill 注入，方便比较结果。
            logger.info("Project skill loading disabled by OCTAVE_AGENT_USE_PROJECT_SKILLS")
            return ""

        skills_dir = self.project_root / "skills"
        if not skills_dir.exists():
            return ""

        skill_blocks = []
        for skill_path in sorted(skills_dir.glob("*/SKILL.md")):
            try:
                # 只抽取最关键的规则，避免把长文档塞满模型上下文。
                guidance = self._extract_skill_guidance(
                    skill_path.read_text(encoding="utf-8"),
                    skill_path,
                )
            except Exception as exc:
                logger.warning(f"Could not load project skill {skill_path}: {exc}")
                continue
            if guidance:
                skill_blocks.append(guidance)

        if not skill_blocks:
            return ""

        logger.info(f"Loaded {len(skill_blocks)} project skill guidance block(s)")
        return "\n\n".join(skill_blocks)

    @staticmethod
    def _extract_skill_guidance(content: str, skill_path: pathlib.Path) -> str:
        """Extract a short prompt-safe summary from a SKILL.md file."""
        name_match = re.search(r'^name:\s*["\']?([^"\'\n]+)', content, re.MULTILINE)
        description_match = re.search(
            r'^description:\s*["\']?([^"\'\n]+)',
            content,
            re.MULTILINE,
        )
        name = name_match.group(1).strip() if name_match else skill_path.parent.name
        description = description_match.group(1).strip() if description_match else ""

        bullets: List[str] = []
        in_relevant_section = False
        for line in content.splitlines():
            stripped = line.strip()
            if stripped.startswith("## "):
                # 目前只关心会影响生成质量的章节。
                title = stripped.lstrip("#").strip().lower()
                in_relevant_section = title in {"error handling", "best practices"}
                continue
            if in_relevant_section and stripped.startswith("-"):
                cleaned = re.sub(r"^\-\s*", "", stripped)
                if cleaned:
                    bullets.append(cleaned)
            if len(bullets) >= 8:
                break

        lines = [f"PROJECT SKILL: {name}"]
        if description:
            lines.append(f"Purpose: {description}")
        if bullets:
            lines.append("Relevant rules:")
            lines.extend(f"- {bullet}" for bullet in bullets)
        lines.append("Apply this skill by producing self-contained GNU Octave code, validating syntax, and keeping fixes compatible with GNU Octave.")
        return "\n".join(lines)

    def generate_code(
            self,
            prompt: str,
            conversation_history: Optional[List[Dict[str, str]]] = None,
            progress_callback: Optional[Callable[[int], None]] = None,
            few_shot_examples: Optional[List[Dict]] = None,
    ) -> str:
        """
        Generate Octave code based on the provided prompt.

        Args:
            prompt: The prompt describing the code to generate
            conversation_history: Optional conversation history for context
            progress_callback: Optional callback function for progress updates
            few_shot_examples: Optional list of similar code generation examples from RAG

        Returns:
            Generated Octave code as string
        """
        logger.debug(f"Prompt summary: {prompt[:50]}...")

        if progress_callback:
            progress_callback(10)

        messages = [{"role": "system", "content": self.system_message}]

        few_shot_text = ""
        if few_shot_examples:
            # RAG 案例作为普通 user 消息注入，保持系统提示词相对稳定。
            few_shot_text = self._build_few_shot_gen_block(few_shot_examples)
            logger.info(f"Injected {len(few_shot_examples)} few-shot examples into generation prompt")

        if few_shot_text:
            messages.append(
                {"role": "user", "content": few_shot_text}
            )

        if conversation_history and not self.is_local:
            # 云端模型上下文够大，可以带完整历史让修改请求更自然。
            messages.extend(conversation_history)
            logger.debug(
                f"Added {len(conversation_history)} messages from conversation history")
        elif conversation_history and self.is_local:
            # 本地模型只带最后两条，给一点上下文但不挤爆 token。
            recent_history = conversation_history[-2:] if len(conversation_history) > 2 else conversation_history
            messages.extend(recent_history)
            logger.debug(
                f"Added {len(recent_history)} recent messages from conversation history for local model")

        gen_prompt = (
            # 这里把输出约束写得很直白，减少 Markdown 和解释文字混进代码。
            "Generate one self-contained GNU Octave script for this task.\n"
            "Return code only, with no Markdown fences or explanations.\n"
            "Do not use pause, drawnow, save, saveas, GUI dialogs, or MATLAB-only syntax.\n"
            f"Task: {prompt}"
        )
        if few_shot_text:
            gen_prompt += "\n\nUse the reference examples above as guidance."

        messages.append(
            {"role": "user", "content": gen_prompt}
        )

        if progress_callback:
            progress_callback(20)

        try:
            logger.debug(f"Calling LLM API with model: {self.model}")

            if progress_callback:
                progress_callback(30)
            
            if self.is_local:
                # 本地模型温度低一点，优先稳定可运行。
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0.2,
                    max_tokens=self.local_max_tokens
                )
            else:
                # 云端模型稍微放开一点，复杂任务更容易生成完整结构。
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0.4,
                    max_tokens=2000,
                    top_p=0.9,
                    frequency_penalty=0.1,
                    presence_penalty=0.1
                )

            if progress_callback:
                progress_callback(70)

            code = response.choices[0].message.content.strip()
            logger.debug(f"Received {len(code)} characters of code from API")

            if progress_callback:
                progress_callback(90)

            cleaned_code = self._clean_code(code)

            if progress_callback:
                progress_callback(100)

            if not self._validate_has_code(cleaned_code):
                # 清理完仍不像代码，基本就是模型没听懂输出格式。
                logger.warning("phi:mini returned prose instead of code, retrying...")
                return self._retry_with_minimal_prompt(prompt)

            return cleaned_code
        except Exception as e:
            logger.error(f"Error generating code: {e}")

            if progress_callback:
                progress_callback(100)

            return f"% Error generating code: {e}"

    # 在 generate_code() 末尾加输出验证
    def _validate_has_code(self, text: str) -> bool:
        """Check model actually returned code, not prose."""
        return "=" in text or "function" in text or "%" in text

    def fix_code(
            self,
            code: str,
            error_messages: List[str],
            progress_callback: Optional[Callable[[int], None]] = None,
            few_shot_examples: Optional[List[Dict]] = None,
    ) -> str:
        """
        Fix Octave code based on error messages.

        Args:
            code: The original Octave code.
            error_messages: A list of error messages to address.
            progress_callback: Optional callback function for progress updates
            few_shot_examples: Optional list of similar error-fix cases from RAG

        Returns:
            Fixed Octave code.
        """
        logger.info(f"Fixing code with {len(error_messages)} error messages")

        if progress_callback:
            progress_callback(10)

        base_system_message = """
        You are an expert GNU Octave programmer specializing in fixing code errors.
        Correct the provided Octave code based on the error messages.
        Return ONLY the corrected code without explanations.
        """

        if not self.is_local:
            system_message = base_system_message + "\n\n" + """
        As an advanced Octave programmer, you should:
        1. Identify the root cause of each error
        2. Provide comprehensive fixes that address the underlying issues
        3. Suggest improvements to prevent similar errors in the future
        4. Ensure the fixed code follows best practices
        5. Maintain compatibility with GNU Octave syntax and behavior
        """
        else:
            system_message = base_system_message
        if self.project_skill_guidance:
            # 修复提示也带项目规则，避免模型修成 MATLAB 风格。
            system_message = system_message + "\n\n" + self.project_skill_guidance

        few_shot_text = ""
        if few_shot_examples:
            # 错误修复案例一般比生成案例更短，适合直接拼进错误上下文。
            few_shot_text = self._build_few_shot_fix_block(few_shot_examples)
            logger.info(f"Injected {len(few_shot_examples)} few-shot examples into fix prompt")

        error_context = f"\nError messages:\n{' '.join(error_messages)}\n"
        if few_shot_text:
            error_context = few_shot_text + "\n" + error_context

        prompt = f"""
        The following GNU Octave code has errors:

        ```octave
        {code}
        ```

        {error_context}

        Please fix the code and return ONLY the corrected version.
        """

        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": prompt}
        ]

        logger.debug("Prepared messages for code fixing")

        if progress_callback:
            progress_callback(30)

        try:
            logger.debug(f"Calling OpenAI API with model: {self.model}")

            if progress_callback:
                progress_callback(40)

            if self.is_local:
                # 修代码比生成更需要保守，温度固定低值。
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0.2,
                    max_tokens=self.local_max_tokens
                )
            else:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0.2,
                    max_tokens=2000,
                    top_p=0.9,
                    frequency_penalty=0.1,
                    presence_penalty=0.1
                )

            if progress_callback:
                progress_callback(80)

            fixed_code = response.choices[0].message.content.strip()
            logger.debug(
                f"Received {len(fixed_code)} characters of fixed code")

            clean_code = self._clean_code(fixed_code)

            if progress_callback:
                progress_callback(100)  # Complete

            return clean_code
        except Exception as e:
            logger.error(f"Error fixing code: {e}")

            if progress_callback:
                progress_callback(100)  # Complete (but with error)

            return code  # Return original code if fixing fails

    def _retry_with_minimal_prompt(self, prompt: str) -> str:
        """Fallback for small models that output prose instead of code."""
        # 第二次提示刻意短，给小模型留出更多空间写完整脚本。
        minimal = (
            "Write one runnable GNU Octave script only. No text before or after. "
            "No pause, drawnow, save, saveas, GUI dialogs, or Markdown fences. "
            f"Task: {prompt[:300]}"
        )
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": minimal}],
                temperature=0.2,
                max_tokens=self.local_retry_max_tokens,
            )
            return self._clean_code(response.choices[0].message.content.strip())
        except Exception as e:
            logger.error(f"Retry failed: {e}")
            return f"% Code generation failed for: {prompt[:80]}"

    @staticmethod
    def _clean_code(code: str) -> str:
        # 模型偶尔会包 Markdown，这里只剥壳，不改代码本身。
        code = code.strip()
        fenced = re.search(
            r"```(?:matlab|octave|m)?\s*(.*?)```",
            code,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if fenced:
            code = fenced.group(1)
        else:
            code = re.sub(r"^```(?:matlab|octave|m)?\s*\n?", "", code, flags=re.IGNORECASE)
            code = re.sub(r"\n?```\s*$", "", code)
        return code.strip()

    @staticmethod
    def _build_few_shot_fix_block(examples: List[Dict]) -> str:
        parts = [
            "=== REFERENCE: Similar Error-Fix Examples ===",
            "Use these patterns to guide your fix. Do not copy an example wholesale "
            "unless it matches the current task; preserve the user's simulation intent.\n"
        ]
        for i, ex in enumerate(examples, 1):
            # few-shot 只截取前几百字符，避免参考样例喧宾夺主。
            task = ex.get("prompt", "Unknown task")
            error = ex.get("error_message", "Unknown error")
            fixed = ex.get("fixed_code", "")
            if len(fixed) > 400:
                fixed = fixed[:400] + "\n... [truncated]"
            parts.append(
                f"--- Example {i} ---\n"
                f"Task/pattern: {task}\n"
                f"Error: {error}\n"
                f"Fixed code:\n```octave\n{fixed}\n```\n"
            )
        return "\n".join(parts)

    @staticmethod
    def _build_few_shot_gen_block(examples: List[Dict]) -> str:
        parts = [
            "=== REFERENCE: Similar Code Examples ===",
            "Follow the coding patterns shown. Adapt variables, equations, and outputs "
            "to the current task; do not reuse an unrelated model.\n"
        ]
        for i, ex in enumerate(examples, 1):
            # 生成参考可以稍长一点，因为通常需要看到完整建模模式。
            task = ex.get("prompt", "Unknown task")
            domain = ex.get("domain", "simulation")
            code = ex.get("fixed_code", ex.get("original_code", ""))
            if len(code) > 800:
                code = code[:800] + "\n... [truncated]"
            parts.append(
                f"--- Example {i} ---\n"
                f"Domain: {domain}\n"
                f"Task: {task}\n"
                f"Code:\n```octave\n{code}\n```\n"
            )
        return "\n".join(parts)

    def optimize_code(
            self,
            code: str,
            progress_callback: Optional[Callable[[int], None]] = None
    ) -> str:
        """
        Optimize Octave code for performance and readability.
        Available for both cloud and local models.

        Args:
            code: The Octave code to optimize
            progress_callback: Optional callback function for progress updates

        Returns:
            Optimized Octave code
        """
        if self.is_local:
            logger.info("Optimizing code with local model (limited capability)")
            # Local models can still attempt optimization with adjusted parameters
            pass

        logger.info("Optimizing Octave code")

        if progress_callback:
            progress_callback(10)  # Starting code optimization

        system_message = """
        You are an expert Octave code optimizer.
        Analyze the provided code and improve it in the following ways:
        1. Performance optimization
        2. Code readability and maintainability
        3. Best practices adherence
        4. Error handling and edge cases
        5. Documentation and comments
        
        Return the optimized code with explanations of the changes made.
        """

        prompt = f"""
        Optimize the following GNU Octave code:

        ```octave
        {code}
        ```

        Please provide:
        1. The optimized code
        2. A summary of the changes made and why they improve the code
        """

        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": prompt}
        ]

        if progress_callback:
            progress_callback(30)  # Messages prepared

        try:
            logger.debug(f"Calling LLM API for code optimization: {self.model}")

            if progress_callback:
                progress_callback(50)  # API call started

            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.3,
                max_tokens=2000,
                top_p=0.9,
                frequency_penalty=0.1,
                presence_penalty=0.1
            )

            if progress_callback:
                progress_callback(80)  # API call completed

            optimized_code = response.choices[0].message.content.strip()
            logger.debug(f"Received optimized code: {len(optimized_code)} characters")

            if progress_callback:
                progress_callback(100)  # Complete

            return optimized_code
        except Exception as e:
            logger.error(f"Error optimizing code: {e}")

            if progress_callback:
                progress_callback(100)  # Complete (but with error)

            return code  # Return original code if optimization fails

    def generate_documentation(
            self,
            code: str,
            progress_callback: Optional[Callable[[int], None]] = None
    ) -> str:
        """
        Generate documentation for Octave code.
        Available for both cloud and local models.

        Args:
            code: The Octave code to document
            progress_callback: Optional callback function for progress updates

        Returns:
            Documentation for the code
        """
        if self.is_local:
            logger.info("Generating documentation with local model (limited capability)")
            # Local models can still attempt documentation with adjusted parameters
            pass

        logger.info("Generating documentation for Octave code")

        if progress_callback:
            progress_callback(10)  # Starting documentation generation

        system_message = """
        You are an expert technical writer specializing in Octave documentation.
        Generate comprehensive documentation for the provided Octave code that includes:
        1. Overview of what the code does
        2. Detailed explanation of functions, variables, and parameters
        3. Usage examples
        4. Edge cases and limitations
        5. Performance considerations
        
        Use clear, concise language and follow best practices for technical documentation.
        """

        prompt = f"""
        Generate comprehensive documentation for the following GNU Octave code:

        ```octave
        {code}
        ```

        Please structure the documentation as follows:
        - Overview
        - Function Reference
        - Usage Examples
        - Edge Cases
        - Performance Considerations
        """

        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": prompt}
        ]

        if progress_callback:
            progress_callback(30)  # Messages prepared

        try:
            logger.debug(f"Calling LLM API for documentation generation: {self.model}")

            if progress_callback:
                progress_callback(50)  # API call started

            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.3,
                max_tokens=2000,
                top_p=0.9,
                frequency_penalty=0.1,
                presence_penalty=0.1
            )

            if progress_callback:
                progress_callback(80)  # API call completed

            documentation = response.choices[0].message.content.strip()
            logger.debug(f"Received documentation: {len(documentation)} characters")

            if progress_callback:
                progress_callback(100)  # Complete

            return documentation
        except Exception as e:
            logger.error(f"Error generating documentation: {e}")

            if progress_callback:
                progress_callback(100)  # Complete (but with error)

            return ""  # Return empty string if documentation generation fails
