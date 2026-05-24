"""Error learning and prompt improvement system for Octave AI Agent."""

import re
from typing import List, Dict, Optional
from pathlib import Path
import json
from datetime import datetime

from .logger import logger
from .rag_retriever import RAGRetriever

class ErrorLearner:
    """Handles learning from errors and updating the prompt with new prevention rules."""
    
    def __init__(
        self,
        prompt_path: str = ".octave_ai_prompt",
        enable_rag: bool = True,
        rag_max_examples: int = 3,
        rag_similarity_threshold: float = 0.1,
        rag_case_store_path: Optional[str] = None,
        rag_read_only: bool = False,
    ):
        """Initialize the error learner.
        
        Args:
            prompt_path: Path to the Octave prompt file
            enable_rag: Whether to enable RAG case storage and retrieval
            rag_max_examples: Maximum number of examples to retrieve per query
            rag_similarity_threshold: Minimum similarity score for retrieval
            rag_case_store_path: Optional path to a custom RAG case store
            rag_read_only: Whether to prevent all experiment-time learning writes
        """
        project_root = Path(__file__).resolve().parents[2]
        raw_prompt_path = Path(prompt_path)
        # prompt_path 支持绝对路径，也支持相对项目根目录的路径。
        self.prompt_path = (
            raw_prompt_path
            if raw_prompt_path.is_absolute()
            else project_root / raw_prompt_path
        )
        self.error_history_path = project_root / "error_history.json"
        self.error_history = self._load_error_history()
        self.enable_rag = enable_rag
        self.rag_read_only = rag_read_only
        
        if enable_rag:
            if rag_case_store_path:
                # 自定义 case store 方便评测时切不同数据集。
                raw_store_path = Path(rag_case_store_path)
                case_store_path = (
                    raw_store_path
                    if raw_store_path.is_absolute()
                    else project_root / raw_store_path
                )
            else:
                # 默认把案例库放在项目根目录，和运行输出分开。
                case_store_path = project_root / "rag_cases.json"

            self.rag = RAGRetriever(
                case_store_path=str(case_store_path),
                max_examples=rag_max_examples,
                similarity_threshold=rag_similarity_threshold,
                read_only=rag_read_only,
            )
            logger.info("RAG system enabled in ErrorLearner")
        else:
            self.rag = None
            logger.info("RAG system disabled in ErrorLearner")
        
    def _load_error_history(self) -> Dict:
        """Load the error history from file."""
        if self.error_history_path.exists():
            with open(self.error_history_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {"errors": [], "last_update": None}
    
    def _save_error_history(self):
        """Save the error history to file."""
        with open(self.error_history_path, 'w', encoding='utf-8') as f:
            json.dump(self.error_history, f, indent=2, ensure_ascii=False)
            
    def _load_prompt(self) -> str:
        """Load the current prompt file."""
        if not self.prompt_path.exists():
            raise FileNotFoundError(f"Prompt file not found at {self.prompt_path}")
        with open(self.prompt_path, 'r', encoding='utf-8') as f:
            return f.read()
            
    def _save_prompt(self, content: str):
        """Save the updated prompt file."""
        with open(self.prompt_path, 'w', encoding='utf-8') as f:
            f.write(content)
            
    def _extract_error_prevention_section(self, prompt: str) -> str:
        """Extract the ERROR PREVENTION section from the prompt."""
        pattern = r"8\. ERROR PREVENTION:(.*?)(?=\n\n|\Z)"
        match = re.search(pattern, prompt, re.DOTALL)
        if match:
            return match.group(1).strip()
        return ""
        
    def _update_error_prevention_section(self, prompt: str, new_rules: List[str]) -> str:
        """Update the ERROR PREVENTION section with new rules."""
        pattern = r"8\. ERROR PREVENTION:.*?(?=\n\n|\Z)"
        prompt_without_section = re.sub(pattern, "", prompt, flags=re.DOTALL).strip()
        new_section = "8. ERROR PREVENTION:\n    " + "\n    ".join(new_rules)
        return f"{prompt_without_section}\n\n{new_section}\n"
        
    def learn_from_error(
        self,
        error_message: str,
        fixed_code: str,
        original_code: str,
        prompt: str = "",
        verified_success: bool = False,
        execution_passed: bool = False,
    ) -> bool:
        """Learn from an error and update the prompt if necessary.
        
        Args:
            error_message: The error message that was encountered
            fixed_code: The code after the error was fixed
            original_code: The code before the error was fixed
            prompt: The original prompt that generated the code
            verified_success: Whether the fixed code was verified by execution
            execution_passed: Whether the verification execution passed
            
        Returns:
            bool: True if the prompt was updated, False otherwise
        """
        error_type = self._classify_error(error_message)

        if self.rag_read_only:
            # 只读模式用于实验评测，避免测试过程污染案例库。
            logger.info("Error learning is read-only; skipped prompt/history/RAG writes")
            return False

        error_info = {
            "timestamp": datetime.now().isoformat(),
            "error_message": error_message,
            "error_type": error_type,
            "original_code": original_code,
            "fixed_code": fixed_code,
            "prompt": prompt,
            "verified_success": verified_success,
            "execution_passed": execution_passed,
        }
        
        self.error_history["errors"].append(error_info)
        self.error_history["last_update"] = datetime.now().isoformat()
        
        if self.rag:
            # RAG 里也记录质量分，未验证修复不给太高权重。
            self.rag.add_case(
                error_message=error_message,
                error_type=error_type,
                original_code=original_code,
                fixed_code=fixed_code,
                prompt=prompt,
                success=verified_success and execution_passed,
                case_kind="fix",
                quality_score=0.85 if verified_success and execution_passed else 0.35,
                verified_success=verified_success,
                execution_passed=execution_passed,
            )
        
        new_rule = self._generate_prevention_rule(error_info)
        if not new_rule:
            # 不是每个错误都值得写进长期 prompt，没规则就只保存历史。
            self._save_error_history()
            return False
            
        try:
            current_prompt = self._load_prompt()
            current_rules = self._extract_error_prevention_section(current_prompt).split("\n    ")
            current_rules = [rule.strip() for rule in current_rules if rule.strip()]
            
            if new_rule not in current_rules:
                # 避免同一条防错规则重复追加，prompt 会越长越难控。
                current_rules.append(new_rule)
                updated_prompt = self._update_error_prevention_section(current_prompt, current_rules)
                self._save_prompt(updated_prompt)
                self._save_error_history()
                return True

        except Exception as e:
            logger.error(f"Error updating prompt: {e}")
            self._save_error_history()
            return False
            
        self._save_error_history()
        return False
    
    def retrieve_similar_cases(self, error_message: str, code: str = "") -> List[Dict]:
        """Retrieve similar error-fix cases using RAG.
        
        Args:
            error_message: Current error message to find similar cases for
            code: Current code context (optional)
            
        Returns:
            List of similar cases with similarity scores
        """
        if not self.rag:
            logger.debug("RAG not available, cannot retrieve cases")
            return []
        # 统一从 RAGRetriever 取修复案例，调用方不用关心索引细节。
        return self.rag.retrieve_fix(error_message, code)

    def learn_generation_case(self, prompt: str, code: str) -> bool:
        """
        Store a successfully executed task as a future generation example.

        Unlike error learning, this does not update prompt prevention rules or
        error_history; it only grows the verified RAG generation store.
        """
        if self.rag_read_only:
            logger.info("RAG learning is read-only; skipped generation case")
            return False
        if not self.rag or not prompt.strip() or not code.strip():
            return False
        return self.rag.add_generation_case(prompt=prompt, code=code)

    def get_rag_stats(self) -> Dict:
        """Get statistics about the RAG case store."""
        if not self.rag:
            return {"enabled": False}
        stats = self.rag.get_stats()
        stats["enabled"] = True
        return stats
        
    def _classify_error(self, error_message: str) -> str:
        """Classify the type of error based on the error message."""
        error_message = error_message.lower()

        if "index" in error_message and ("exceeds" in error_message or "bounds" in error_message):
            # Octave 里数组越界很常见，单独分类便于生成针对性规则。
            return "array_bounds"
        elif "dimension" in error_message or "size" in error_message:
            return "dimension_mismatch"
        elif "type" in error_message or "class" in error_message:
            return "type_error"
        elif "undefined" in error_message or "not found" in error_message:
            return "undefined_variable"
        elif "syntax" in error_message:
            return "syntax_error"
        else:
            return "other"
            
    def _generate_prevention_rule(self, error_info: Dict) -> Optional[str]:
        """Generate a prevention rule based on the error information."""
        error_type = error_info["error_type"]
        error_message = error_info["error_message"]

        if error_type == "array_bounds":
            return "Always validate array indices against array dimensions using size() or length() before indexing operations to prevent 'Index exceeds array bounds' errors."
        elif error_type == "dimension_mismatch":
            return "Verify matrix dimensions match before operations using size() and assert() to prevent dimension mismatch errors."
        elif error_type == "type_error":
            return "Validate variable types using isa() or class() before operations to ensure type compatibility."
        elif error_type == "undefined_variable":
            return "Check for variable existence using exist() before using variables to prevent 'Undefined variable' errors."
        elif error_type == "syntax_error":
            return "Validate Octave syntax before execution to catch syntax errors early."
        else:
            if "assert" in error_message:
                return f"Add appropriate assert() statements to validate conditions that caused: {error_message}"
            return None
