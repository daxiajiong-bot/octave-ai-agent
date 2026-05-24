"""
Tests for RAG retriever and few-shot learning system.
"""

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.utils.rag_retriever import RAGRetriever, CaseEmbedder
from src.utils.few_shot_builder import FewShotBuilder


class TestCaseEmbedder:
    def test_tokenize(self):
        embedder = CaseEmbedder()
        tokens = embedder._tokenize("Hello world error_index = 5")
        assert "hello" in tokens
        assert "world" in tokens
        assert "error_index" in tokens

    def test_fit_transform(self):
        docs = [
            "Index exceeds array bounds",
            "Dimension mismatch in matrix",
            "Undefined variable x",
        ]
        embedder = CaseEmbedder()
        vectors = embedder.fit_transform(docs)
        assert len(vectors) == 3
        assert all(len(v) == len(embedder.vocabulary) for v in vectors)

    def test_similarity_identical(self):
        docs = ["same text here", "completely different"]
        embedder = CaseEmbedder()
        vectors = embedder.fit_transform(docs)
        sim = RAGRetriever._cosine_similarity(vectors[0], vectors[0])
        assert abs(sim - 1.0) < 1e-6

    def test_similarity_different(self):
        docs = ["index array bounds exceeds", "plot figure display graph"]
        embedder = CaseEmbedder()
        vectors = embedder.fit_transform(docs)
        sim = RAGRetriever._cosine_similarity(vectors[0], vectors[1])
        assert sim < 0.5


class TestRAGRetriever:
    @pytest.fixture(autouse=True)
    def setup(self, tmp_path):
        self.store_path = str(tmp_path / "rag_cases.json")
        self.retriever = RAGRetriever(
            case_store_path=self.store_path,
            max_examples=3,
            similarity_threshold=0.0,
        )

    def test_add_and_retrieve(self):
        self.retriever.add_case(
            error_message="Index exceeds array bounds",
            error_type="array_bounds",
            original_code="x = a(10)",
            fixed_code="x = a(min(10, length(a)))",
            prompt="array access",
            success=True,
        )
        results = self.retriever.retrieve("Index exceeds bounds", "x = a(10)")
        assert len(results) == 1
        assert results[0]["error_type"] == "array_bounds"
        assert "similarity_score" in results[0]

    def test_add_generation_case_and_retrieve(self):
        added = self.retriever.add_generation_case(
            prompt="仿真阻尼弹簧系统并绘制位移曲线",
            code="m = 1; c = 0.2; k = 4; x = 1; figure; plot(x); fprintf('ok\\n');",
        )

        results = self.retriever.retrieve_generation("画一个弹簧振子位移图")

        assert added is True
        assert len(results) == 1
        assert results[0]["case_kind"] == "generation"
        assert results[0]["verified_success"] is True

    def test_duplicate_generation_case_is_skipped(self):
        first = self.retriever.add_generation_case(
            prompt="仿真 SIR 传染病模型",
            code="N = 1000; figure; plot(1:N); fprintf('ok\\n');",
        )
        second = self.retriever.add_generation_case(
            prompt="仿真 SIR 传染病模型",
            code="N = 1000; figure; plot(1:N); fprintf('ok\\n');",
        )

        assert first is True
        assert second is False
        assert len(self.retriever.cases) == 1

    def test_empty_retrieval(self):
        results = self.retriever.retrieve("any error")
        assert results == []

    def test_max_examples_limit(self):
        for i in range(10):
            self.retriever.add_case(
                error_message=f"Error type A number {i}",
                error_type="type_error",
                original_code=f"code_{i}",
                fixed_code=f"fix_{i}",
            )
        results = self.retriever.retrieve("Error type A")
        assert len(results) <= 3

    def test_stats(self):
        self.retriever.add_case(
            error_message="Error 1",
            error_type="syntax_error",
            original_code="a = 1",
            fixed_code="a = 1;",
            success=True,
        )
        self.retriever.add_case(
            error_message="Error 2",
            error_type="syntax_error",
            original_code="b = 2",
            fixed_code="b = 2;",
            success=False,
        )
        stats = self.retriever.get_stats()
        assert stats["total_cases"] == 2
        assert stats["success_rate"] == 0.5
        assert stats["type_distribution"]["syntax_error"] == 2
        assert "indexed_cases" in stats

    def test_persistence(self):
        self.retriever.add_case(
            error_message="Persistent error",
            error_type="other",
            original_code="x = 1",
            fixed_code="x = 1;",
        )
        new_retriever = RAGRetriever(case_store_path=self.store_path)
        assert len(new_retriever.cases) == 1

    def test_read_only_does_not_write_cases(self):
        readonly = RAGRetriever(
            case_store_path=self.store_path,
            max_examples=3,
            similarity_threshold=0.0,
            read_only=True,
        )

        added = readonly.add_case(
            error_message="Read only error",
            error_type="other",
            original_code="x = 1",
            fixed_code="x = 1;",
        )

        assert added is False
        assert readonly.cases == []
        assert not Path(self.store_path).exists()

    def test_clear(self):
        self.retriever.add_case(
            error_message="Temp error",
            error_type="other",
            original_code="x",
            fixed_code="x = 1",
        )
        self.retriever.clear()
        assert len(self.retriever.cases) == 0
        assert len(self.retriever.vectors) == 0

    def test_generation_retrieval_filters_fix_cases(self):
        self.retriever.add_case(
            error_message="",
            error_type="none",
            original_code="x = 1; disp(x);",
            fixed_code="x = 1; disp(x);",
            prompt="Simulate a clean oscillator",
            success=True,
            case_kind="generation",
            task_id="oscillator",
            domain="ode",
            quality_score=0.95,
        )
        self.retriever.add_case(
            error_message="Undefined variable",
            error_type="undefined_variable",
            original_code="plot(t, x)",
            fixed_code="t = 1:10; x = t; plot(t, x);",
            prompt="Fix missing variables",
            success=True,
            case_kind="fix",
            quality_score=0.95,
        )

        results = self.retriever.retrieve_generation("oscillator ode")

        assert len(results) == 1
        assert results[0]["case_kind"] == "generation"
        assert results[0]["task_id"] == "oscillator"
        assert "vector_similarity" in results[0]

    def test_chinese_simulation_query_matches_domain_case(self):
        self.retriever.add_case(
            error_message="",
            error_type="none",
            original_code="beta = 0.3; gamma = 0.08; disp(beta + gamma);",
            fixed_code="beta = 0.3; gamma = 0.08; disp(beta + gamma);",
            prompt="Simulate an SIR epidemic model and print peak infected.",
            success=True,
            case_kind="generation",
            task_id="ode_sir_epidemic",
            domain="ode",
            quality_score=0.95,
        )
        self.retriever.add_case(
            error_message="",
            error_type="none",
            original_code="fs = 100; x = sin(1:10); disp(fs);",
            fixed_code="fs = 100; x = sin(1:10); disp(fs);",
            prompt="Compute FFT spectrum for a noisy sine signal.",
            success=True,
            case_kind="generation",
            task_id="signal_noisy_sine_fft",
            domain="signal",
            quality_score=0.95,
        )

        results = self.retriever.retrieve_generation("帮我仿真一个疫情传播模型，输出感染峰值")

        assert results[0]["task_id"] == "ode_sir_epidemic"
        assert results[0]["inferred_query_domain"] == "ode"

    def test_low_quality_and_prose_cases_are_not_indexed(self):
        self.retriever.add_case(
            error_message="",
            error_type="none",
            original_code="Certainly! ```octave\nx = 1;\n```",
            fixed_code="Certainly! ```octave\nx = 1;\n```",
            prompt="bad markdown case",
            success=True,
            case_kind="generation",
            quality_score=0.95,
        )
        self.retriever.add_case(
            error_message="",
            error_type="none",
            original_code="x = 1; disp(x);",
            fixed_code="x = 1; disp(x);",
            prompt="low quality case",
            success=True,
            case_kind="generation",
            quality_score=0.2,
        )

        assert self.retriever.retrieve_generation("case") == []

    def test_unverified_fix_cases_are_not_retrieved(self):
        self.retriever.add_case(
            error_message="Undefined variable x",
            error_type="undefined_variable",
            original_code="plot(t, x)",
            fixed_code="x = 1:10; plot(x);",
            success=True,
            case_kind="fix",
            quality_score=0.9,
            verified_success=False,
            execution_passed=False,
        )

        results = self.retriever.retrieve_fix("Undefined variable x", "plot(t, x)")

        assert results == []


class TestFewShotBuilder:
    def test_build_fix_block(self):
        builder = FewShotBuilder(max_examples=2)
        cases = [
            {
                "error_message": "Index exceeds array bounds",
                "original_code": "x = a(100)",
                "fixed_code": "x = a(min(100, length(a)))",
                "similarity_score": 0.85,
            },
            {
                "error_message": "Dimension mismatch",
                "original_code": "A * B",
                "fixed_code": "A * B'",
                "similarity_score": 0.6,
            },
        ]
        result = builder.build_for_fix(cases, "Index error", "x = a(200)")
        assert "FEW-SHOT EXAMPLES" in result
        assert "Example 1" in result
        assert "Example 2" in result
        assert "CURRENT TASK" in result
        assert "Index error" in result

    def test_build_generation_block(self):
        builder = FewShotBuilder(max_examples=1)
        cases = [
            {
                "prompt": "ODE solver for spring",
                "fixed_code": "function y = spring(t, y)",
            },
        ]
        result = builder.build_for_generation(cases, "new task")
        assert "FEW-SHOT EXAMPLES" in result
        assert "ODE solver for spring" in result
        assert "CURRENT TASK" in result

    def test_empty_cases(self):
        builder = FewShotBuilder()
        assert builder.build_for_fix([], "err", "code") == ""
        assert builder.build_for_generation([], "task") == ""

    def test_truncation(self):
        builder = FewShotBuilder(max_code_length=10)
        long_code = "x" * 100
        cases = [
            {
                "error_message": "err",
                "original_code": long_code,
                "fixed_code": long_code,
            },
        ]
        result = builder.build_for_fix(cases, "err", long_code)
        assert "[truncated]" in result

    def test_token_estimation(self):
        builder = FewShotBuilder()
        text = "Hello world " * 100
        estimate = builder.estimate_token_count(text)
        assert estimate > 0
        assert isinstance(estimate, int)


class TestErrorLearnerRAGIntegration:
    @pytest.fixture(autouse=True)
    def setup(self, tmp_path):
        self.prompt_path = tmp_path / ".test_prompt"
        self.prompt_path.write_text(
            "Test prompt\n\n8. ERROR PREVENTION:\n    rule1\n    rule2\n"
        )
        self.rag_store_path = str(tmp_path / "rag_cases.json")
        from src.utils.error_learner import ErrorLearner
        self.learner = ErrorLearner(
            prompt_path=str(self.prompt_path),
            enable_rag=True,
            rag_max_examples=3,
        )
        self.learner.rag = None
        from src.utils.rag_retriever import RAGRetriever
        self.learner.rag = RAGRetriever(
            case_store_path=self.rag_store_path,
            max_examples=3,
            similarity_threshold=0.0,
        )

    def test_learn_stores_in_rag(self):
        self.learner.learn_from_error(
            error_message="Index exceeds array bounds",
            fixed_code="x = a(1)",
            original_code="x = a(100)",
            prompt="test task",
            verified_success=True,
            execution_passed=True,
        )
        assert len(self.learner.rag.cases) == 1
        assert self.learner.rag.cases[0]["error_type"] == "array_bounds"
        assert self.learner.rag.cases[0]["verified_success"] is True

    def test_retrieve_similar(self):
        self.learner.learn_from_error(
            error_message="Index exceeds array bounds",
            fixed_code="x = a(min(10, length(a)));",
            original_code="x = a(10);",
            prompt="test",
            verified_success=True,
            execution_passed=True,
        )
        results = self.learner.retrieve_similar_cases("Index bounds")
        assert len(results) >= 1

    def test_learn_generation_case_stores_in_rag(self):
        stored = self.learner.learn_generation_case(
            prompt="绘制阻尼弹簧系统",
            code="m = 1; figure; plot(m); fprintf('ok\\n');",
        )

        assert stored is True
        assert self.learner.rag.cases[0]["case_kind"] == "generation"
        assert self.learner.rag.cases[0]["verified_success"] is True

    def test_rag_stats(self):
        stats = self.learner.get_rag_stats()
        assert stats["enabled"] is True
        assert "total_cases" in stats

    def test_rag_disabled(self):
        from src.utils.error_learner import ErrorLearner
        learner_no_rag = ErrorLearner(
            prompt_path=str(self.prompt_path),
            enable_rag=False,
        )
        assert learner_no_rag.rag is None
        assert learner_no_rag.retrieve_similar_cases("error") == []
        stats = learner_no_rag.get_rag_stats()
        assert stats["enabled"] is False

    def test_read_only_learner_does_not_mutate_store_or_prompt(self, tmp_path):
        from src.utils.error_learner import ErrorLearner

        prompt_path = tmp_path / ".prompt"
        prompt_path.write_text("Prompt\n\n8. ERROR PREVENTION:\n    keep\n", encoding="utf-8")
        store_path = tmp_path / "frozen_rag.json"
        store_payload = {
            "cases": [
                {
                    "case_kind": "generation",
                    "task_id": "existing",
                    "domain": "ode",
                    "error_message": "",
                    "error_type": "none",
                    "original_code": "x = 1; disp(x);",
                    "fixed_code": "x = 1; disp(x);",
                    "prompt": "existing task",
                    "success": True,
                    "quality_score": 0.9,
                    "verified_success": True,
                    "execution_passed": True,
                }
            ]
        }
        store_path.write_text(json.dumps(store_payload, ensure_ascii=False), encoding="utf-8")

        learner = ErrorLearner(
            prompt_path=str(prompt_path),
            enable_rag=True,
            rag_case_store_path=str(store_path),
            rag_read_only=True,
        )

        assert learner.learn_from_error(
            error_message="Index exceeds array bounds",
            fixed_code="x = a(1);",
            original_code="x = a(100);",
            verified_success=True,
            execution_passed=True,
        ) is False
        assert prompt_path.read_text(encoding="utf-8") == "Prompt\n\n8. ERROR PREVENTION:\n    keep\n"
        assert json.loads(store_path.read_text(encoding="utf-8")) == store_payload
