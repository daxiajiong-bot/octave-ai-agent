"""
Retrieval-Augmented Generation (RAG) system for Octave AI Agent.

Provides similarity-based retrieval of historical error-fix examples
to inject as few-shot demonstrations into LLM prompts.
"""

import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

from .logger import logger


class CaseEmbedder:
    """
    Lightweight simulation-oriented TF-IDF embedder.

    It expands common Chinese/English simulation terms before vectorization
    so user prompts such as "疫情传播模型" can match "SIR epidemic model".
    No external ML dependencies are required.
    """

    SIMULATION_SYNONYMS = {
        "弹簧": ["spring", "mass", "damper", "oscillator", "ode"],
        "阻尼": ["damping", "damper", "oscillator"],
        "振子": ["oscillator", "spring", "ode"],
        "摆": ["pendulum", "angle", "ode"],
        "单摆": ["pendulum", "gravity", "angle"],
        "电路": ["circuit", "rc", "voltage"],
        "电容": ["capacitor", "voltage", "rc"],
        "疫情": ["sir", "epidemic", "infected", "recovered"],
        "感染": ["sir", "infected", "epidemic"],
        "捕食": ["lotka", "volterra", "predator", "prey"],
        "种群": ["population", "logistic", "leslie"],
        "热方程": ["heat", "diffusion", "finite", "difference"],
        "扩散": ["diffusion", "heat", "grid"],
        "蒙特卡洛": ["monte", "carlo", "random", "sampling"],
        "随机游走": ["random", "walk"],
        "队列": ["queue", "arrival", "service", "waiting"],
        "布朗运动": ["brownian", "motion", "stochastic"],
        "信号": ["signal", "sine", "frequency"],
        "频谱": ["fft", "spectrum", "frequency"],
        "傅里叶": ["fft", "spectrum", "frequency"],
        "滤波": ["filter", "lowpass", "fir"],
        "平滑": ["moving", "average", "smooth"],
        "最小二乘": ["least", "squares", "linear", "fit"],
        "特征值": ["eigen", "modes", "matrix"],
        "主成分": ["pca", "covariance", "variance"],
        "积分": ["integration", "simpson", "numerical"],
        "求根": ["root", "bisection", "newton"],
        "二分法": ["bisection", "root", "numerical"],
        "牛顿法": ["newton", "root", "numerical"],
        "优化": ["optimization", "gradient", "descent"],
        "控制": ["control", "pid", "kalman"],
        "卡尔曼": ["kalman", "filter", "estimate"],
        "期权": ["option", "black", "scholes", "monte", "carlo"],
        "抛体": ["projectile", "trajectory", "range"],
        "反应": ["reaction", "kinetics", "concentration"],
    }

    ENGLISH_SYNONYMS = {
        "epidemic": ["sir", "infected", "recovered"],
        "infection": ["sir", "infected", "epidemic"],
        "predator": ["lotka", "volterra", "prey"],
        "prey": ["lotka", "volterra", "predator"],
        "spring": ["mass", "damper", "oscillator"],
        "damper": ["damping", "oscillator"],
        "pendulum": ["angle", "gravity", "ode"],
        "voltage": ["rc", "circuit", "capacitor"],
        "fft": ["spectrum", "frequency", "signal"],
        "spectrum": ["fft", "frequency", "signal"],
        "queue": ["arrival", "service", "waiting"],
        "simpson": ["integration", "numerical"],
        "bisection": ["root", "numerical"],
        "kalman": ["control", "filter", "estimate"],
    }

    def __init__(self):
        self.vocabulary: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self._doc_count = 0

    def _tokenize(self, text: str) -> List[str]:
        text = text.lower()
        # 同时保留英文词、连续中文、符号和数字，方便中英文 prompt 混合检索。
        tokens = re.findall(r'[a-z_]\w*|[\u4e00-\u9fff]+|[+\-*/=<>!~&|]+|\d+(?:\.\d+)?', text)
        expanded = list(tokens)

        for phrase, synonyms in self.SIMULATION_SYNONYMS.items():
            if phrase in text:
                # 中文任务词命中后扩展英文同义词，让它能匹配历史英文案例。
                expanded.extend(synonyms)

        for token in tokens:
            expanded.extend(self.ENGLISH_SYNONYMS.get(token, []))

        tokens = expanded
        return tokens

    def fit(self, documents: List[str]):
        self.vocabulary = {}
        doc_freq = defaultdict(int)
        self._doc_count = len(documents)

        for doc in documents:
            tokens = set(self._tokenize(doc))
            for token in tokens:
                # 文档频率只计一次，符合 TF-IDF 的常规做法。
                doc_freq[token] += 1

        vocab_idx = 0
        for token in sorted(doc_freq.keys()):
            self.vocabulary[token] = vocab_idx
            vocab_idx += 1
            df = doc_freq[token]
            self.idf[token] = math.log((1 + self._doc_count) / (1 + df)) + 1

    def transform(self, documents: List[str]) -> List[List[float]]:
        vectors = []
        for doc in documents:
            vec = [0.0] * len(self.vocabulary)
            tokens = self._tokenize(doc)
            tf = defaultdict(int)
            for token in tokens:
                tf[token] += 1

            max_tf = max(tf.values()) if tf else 1
            for token, count in tf.items():
                if token in self.vocabulary:
                    idx = self.vocabulary[token]
                    # 归一化 TF，避免长代码里的重复词把相似度拉歪。
                    normalized_tf = 0.5 + 0.5 * (count / max_tf)
                    vec[idx] = normalized_tf * self.idf.get(token, 1.0)

            norm = math.sqrt(sum(v * v for v in vec))
            if norm > 0:
                vec = [v / norm for v in vec]
            vectors.append(vec)
        return vectors

    def fit_transform(self, documents: List[str]) -> List[List[float]]:
        self.fit(documents)
        return self.transform(documents)


class RAGRetriever:
    """
    Retrieves similar error-fix cases from the historical database.
    Uses simulation-aware TF-IDF vectors plus metadata reranking.
    """

    DOMAIN_KEYWORDS = {
        "ode": [
            "ode", "differential", "system", "spring", "oscillator", "sir",
            "epidemic", "lotka", "volterra", "rc", "circuit", "pendulum",
            "logistic", "projectile", "reaction", "kinetics", "微分", "疫情",
            "弹簧", "电路", "摆", "种群", "反应", "抛体",
        ],
        "pde_discretized": ["heat", "diffusion", "finite", "grid", "热", "扩散", "网格"],
        "stochastic": ["random", "queue", "brownian", "walk", "stochastic", "随机", "队列", "布朗"],
        "signal": ["signal", "fft", "spectrum", "frequency", "filter", "sine", "信号", "频谱", "傅里叶", "滤波"],
        "linear_algebra": ["least", "squares", "eigen", "pca", "matrix", "linear", "最小二乘", "特征值", "主成分", "矩阵"],
        "numerical_methods": ["integration", "simpson", "root", "bisection", "newton", "积分", "求根", "二分法", "牛顿"],
        "optimization": ["optimization", "gradient", "projectile", "range", "优化", "梯度"],
        "control": ["control", "pid", "kalman", "控制", "卡尔曼"],
        "monte_carlo": ["monte", "carlo", "option", "black", "scholes", "蒙特卡洛", "期权"],
        "matrix_model": ["leslie", "age", "population", "matrix", "年龄", "矩阵", "种群"],
        "octave_repair": ["error", "undefined", "syntax", "ode45", "index", "错误", "未定义", "语法"],
    }

    def __init__(
        self,
        case_store_path: str = "rag_cases.json",
        max_examples: int = 3,
        similarity_threshold: float = 0.1,
        read_only: bool = False,
    ):
        self.case_store_path = Path(case_store_path)
        self.max_examples = max_examples
        self.similarity_threshold = similarity_threshold
        self.read_only = read_only
        self.cases: List[Dict] = []
        self.embedder = CaseEmbedder()
        self.vectors: List[List[float]] = []
        self.indexed_cases: List[Dict] = []
        self._load_store()
        self._build_index()

    def _load_store(self):
        if self.case_store_path.exists():
            # 读取后先规范字段，兼容旧格式 case。
            with open(self.case_store_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.cases = self._normalize_cases(data.get("cases", []))
                logger.info(f"Loaded {len(self.cases)} RAG cases from store")
        else:
            self.cases = []
            logger.info("No RAG case store found, starting empty")

    def _save_store(self):
        if self.read_only:
            # 评测只读模式下禁止写文件，保证结果可复现。
            logger.info("RAG case store is read-only; skipping save")
            return
        with open(self.case_store_path, 'w', encoding='utf-8') as f:
            json.dump({"cases": self.cases}, f, indent=2, ensure_ascii=False)

    def _build_index(self):
        # 只把成功且内容像代码的案例放进索引，脏数据先过滤掉。
        self.indexed_cases = [case for case in self.cases if self._is_indexable(case)]
        if not self.indexed_cases:
            self.vectors = []
            return

        documents = [self._case_to_text(case) for case in self.indexed_cases]
        self.vectors = self.embedder.fit_transform(documents)
        logger.debug(f"Built RAG index with {len(self.indexed_cases)} cases")

    def add_case(
        self,
        error_message: str,
        error_type: str,
        original_code: str,
        fixed_code: str,
        prompt: str = "",
        success: bool = True,
        case_kind: str = "fix",
        task_id: str = "",
        domain: str = "",
        quality_score: float = 0.7,
        verified_success: Optional[bool] = None,
        execution_passed: Optional[bool] = None,
    ) -> bool:
        if self.read_only:
            logger.info("RAG case store is read-only; skipped adding case")
            return False

        if verified_success is None:
            # 老调用方只传 success 时，默认认为验证状态和 success 一致。
            verified_success = success
        if execution_passed is None:
            execution_passed = success

        case = {
            "case_kind": case_kind,
            "task_id": task_id,
            "domain": domain,
            "error_message": error_message,
            "error_type": error_type,
            "original_code": original_code,
            "fixed_code": fixed_code,
            "prompt": prompt,
            "success": success,
            "quality_score": quality_score,
            "verified_success": verified_success,
            "execution_passed": execution_passed,
        }
        if self._has_duplicate_case(case):
            logger.info("Skipped duplicate RAG case")
            return False

        self.cases.append(case)
        self._save_store()
        self._build_index()
        logger.info(f"Added new RAG case (type={error_type}, success={success})")
        return True

    def retrieve(
        self,
        query_error: str,
        query_code: str = "",
        case_kind: Optional[str] = None,
        domain: Optional[str] = None,
        min_quality: float = 0.5,
    ) -> List[Dict]:
        if not self.indexed_cases:
            logger.debug("RAG store empty, no cases to retrieve")
            return []

        query_text = f"{query_error} {query_code}"
        query_vec = self.embedder.transform([query_text])[0]
        # 没指定领域就从查询文本推断，用于后面的轻量 rerank。
        inferred_domain = domain or self._infer_domain(query_text)
        query_tokens = set(self.embedder._tokenize(query_text))

        similarities = []
        for i, case_vec in enumerate(self.vectors):
            case = self.indexed_cases[i]
            if case_kind and case.get("case_kind") != case_kind:
                continue
            if domain and case.get("domain") and case.get("domain") != domain:
                continue
            if float(case.get("quality_score", 0.0)) < min_quality:
                continue
            sim = self._cosine_similarity(query_vec, case_vec)
            # 向量相似度先算，再叠加领域、任务名和质量分做重排。
            adjusted = self._rerank_score(sim, case, query_tokens, inferred_domain)
            similarities.append((adjusted, sim, i))

        similarities.sort(key=lambda x: x[0], reverse=True)

        results = []
        for adjusted, raw_sim, idx in similarities:
            if adjusted < self.similarity_threshold:
                break
            if len(results) >= self.max_examples:
                break
            case = self.indexed_cases[idx].copy()
            case["similarity_score"] = round(adjusted, 4)
            case["vector_similarity"] = round(raw_sim, 4)
            if inferred_domain:
                case["inferred_query_domain"] = inferred_domain
            results.append(case)

        logger.info(
            f"Retrieved {len(results)} similar cases "
            f"(query='{query_error[:60]}...')"
        )
        return results

    def retrieve_generation(self, prompt: str) -> List[Dict]:
        """Retrieve high-quality generation references for a simulation task."""
        return self.retrieve(
            query_error=prompt,
            query_code="",
            case_kind="generation",
            min_quality=0.75,
        )

    def add_generation_case(
        self,
        prompt: str,
        code: str,
        task_id: str = "",
        domain: str = "",
        quality_score: float = 0.9,
    ) -> bool:
        """Store a verified successful task as a generation reference."""
        return self.add_case(
            error_message="",
            error_type="none",
            original_code=code,
            fixed_code=code,
            prompt=prompt,
            success=True,
            case_kind="generation",
            task_id=task_id,
            domain=domain or self._infer_domain(prompt),
            quality_score=quality_score,
            verified_success=True,
            execution_passed=True,
        )

    def retrieve_fix(self, error_message: str, code: str = "") -> List[Dict]:
        """Retrieve high-quality error-fix examples for a failing Octave script."""
        return self.retrieve(
            query_error=error_message,
            query_code=code,
            case_kind="fix",
            min_quality=0.6,
        )

    @staticmethod
    def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
        if not vec_a or not vec_b:
            return 0.0
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = math.sqrt(sum(a * a for a in vec_a))
        norm_b = math.sqrt(sum(b * b for b in vec_b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    @staticmethod
    def _case_to_text(case: Dict) -> str:
        domain = case.get("domain", "")
        domain_terms = " ".join(RAGRetriever.DOMAIN_KEYWORDS.get(domain, []))
        # 文本化时把元数据和代码片段都放进去，检索时既看任务也看错误形态。
        parts = [
            case.get("case_kind", ""),
            case.get("task_id", ""),
            case.get("domain", ""),
            domain_terms,
            case.get("error_message", ""),
            case.get("error_type", ""),
            case.get("prompt", ""),
            case.get("original_code", "")[:500],
            case.get("fixed_code", "")[:500],
        ]
        return " ".join(parts)

    @classmethod
    def _infer_domain(cls, text: str) -> str:
        lowered = text.lower()
        scores = defaultdict(int)
        for domain, keywords in cls.DOMAIN_KEYWORDS.items():
            for keyword in keywords:
                if keyword.lower() in lowered:
                    scores[domain] += 1
        if not scores:
            return ""
        return max(scores.items(), key=lambda item: item[1])[0]

    @staticmethod
    def _rerank_score(
        vector_score: float,
        case: Dict,
        query_tokens: set,
        inferred_domain: str,
    ) -> float:
        score = vector_score

        if inferred_domain and case.get("domain") == inferred_domain:
            # 领域一致时轻微加分，避免完全靠关键词数量决定。
            score += 0.12

        task_tokens = set(re.split(r"[_\W]+", case.get("task_id", "").lower()))
        task_tokens = {token for token in task_tokens if token}
        overlap = len(task_tokens & query_tokens)
        if overlap:
            score += min(0.08, overlap * 0.02)

        quality = float(case.get("quality_score", 0.5))
        score += max(0.0, quality - 0.75) * 0.04

        return score

    @staticmethod
    def _has_same_text(left: str, right: str) -> bool:
        left_norm = " ".join((left or "").split())
        right_norm = " ".join((right or "").split())
        return bool(left_norm and right_norm) and left_norm == right_norm

    def _has_duplicate_case(self, candidate: Dict) -> bool:
        for case in self.cases:
            if case.get("case_kind") != candidate.get("case_kind"):
                continue
            if self._has_same_text(case.get("prompt", ""), candidate.get("prompt", "")):
                return True
            if self._has_same_text(
                case.get("fixed_code") or case.get("original_code", ""),
                candidate.get("fixed_code") or candidate.get("original_code", ""),
            ):
                return True
        return False

    @staticmethod
    def _normalize_cases(cases: List[Dict]) -> List[Dict]:
        normalized = []
        for case in cases:
            # 旧 case 可能缺字段，这里补默认值，后面逻辑就简单很多。
            item = dict(case)
            item.setdefault("case_kind", "fix" if item.get("error_message") else "generation")
            item.setdefault("task_id", "")
            item.setdefault("domain", item.get("category", ""))
            item.setdefault("quality_score", 0.5)
            item.setdefault("success", True)
            item.setdefault("verified_success", item.get("success", True))
            item.setdefault("execution_passed", item.get("success", True))
            normalized.append(item)
        return normalized

    @staticmethod
    def _is_indexable(case: Dict) -> bool:
        if not case.get("success", False):
            return False
        if case.get("case_kind") == "fix" and not case.get("verified_success", False):
            return False
        code = case.get("fixed_code") or case.get("original_code") or ""
        if not code.strip():
            return False
        # 明显是解释文本或截断片段的内容不要进索引。
        bad_markers = [
            "certainly!",
            "### explanation",
            "```",
            "... [truncated]",
            "make sure you have",
        ]
        lowered = code.lower()
        if any(marker in lowered for marker in bad_markers):
            return False
        code_markers = ("=", "function ", "end", "for ", "while ", "if ", "plot", "fprintf", "disp")
        return any(marker in lowered for marker in code_markers)

    def get_stats(self) -> Dict:
        type_counts = defaultdict(int)
        kind_counts = defaultdict(int)
        domain_counts = defaultdict(int)
        success_count = 0
        for case in self.cases:
            type_counts[case.get("error_type", "other")] += 1
            kind_counts[case.get("case_kind", "unknown")] += 1
            domain_counts[case.get("domain", "unknown")] += 1
            if case.get("success"):
                success_count += 1

        return {
            "total_cases": len(self.cases),
            "indexed_cases": len(self.indexed_cases),
            "success_rate": round(success_count / len(self.cases), 3) if self.cases else 0.0,
            "type_distribution": dict(type_counts),
            "kind_distribution": dict(kind_counts),
            "domain_distribution": dict(domain_counts),
        }

    def clear(self):
        if self.read_only:
            logger.info("RAG case store is read-only; skipped clear")
            return
        self.cases = []
        self.vectors = []
        self._save_store()
        logger.info("RAG case store cleared")
