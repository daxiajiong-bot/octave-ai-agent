import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.octagent import OctaveAIAgent


class TestOctaveAIAgent(unittest.TestCase):
    """Test suite for the OctaveAIAgent orchestration layer."""

    def setUp(self):
        self.mock_llm = MagicMock()
        self.mock_llm.is_local = False
        self.mock_llm.generate_code.return_value = "% Test Octave code\nx = 1;"
        self.mock_llm.fix_code.return_value = "% Fixed Octave code\nx = 2;"

        self.mock_octave = MagicMock()
        self.mock_octave.is_available = True
        self.mock_octave.validate_code.return_value = []
        self.mock_octave.execute_code.return_value = ("Success", {"success": True})

        self.mock_error_learner = MagicMock()
        self.mock_error_learner.rag = None

        self.llm_patch = patch("src.octagent.LLMInterface", return_value=self.mock_llm)
        self.octave_patch = patch(
            "src.octagent.OctaveEngine", return_value=self.mock_octave
        )
        self.error_patch = patch(
            "src.octagent.ErrorLearner", return_value=self.mock_error_learner
        )

        self.mock_llm_class = self.llm_patch.start()
        self.octave_patch.start()
        self.mock_error_learner_class = self.error_patch.start()
        self.agent = OctaveAIAgent(octave_startup=False)

    def tearDown(self):
        self.agent.octave.shutdown.reset_mock()
        del self.agent
        self.error_patch.stop()
        self.octave_patch.stop()
        self.llm_patch.stop()

    def test_add_message(self):
        self.agent.add_message("user", "Test message")
        self.assertEqual(len(self.agent.conversation_history), 1)
        self.assertEqual(self.agent.conversation_history[0]["role"], "user")
        self.assertEqual(self.agent.conversation_history[0]["content"], "Test message")

    def test_generate_octave_code(self):
        code = self.agent.generate_octave_code("Create x")

        self.assertIn("x = 1", code)
        self.mock_llm.generate_code.assert_called_once_with(
            "Create x",
            conversation_history=self.agent.conversation_history,
            progress_callback=None,
            few_shot_examples=None,
        )

    def test_constructor_passes_base_url_and_experiment_flags(self):
        agent = OctaveAIAgent(
            octave_startup=False,
            model="qwen3.5-plus",
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            enable_rag=True,
            rag_case_store_path="evals/rag_cases_thesis40_frozen.json",
            rag_read_only=True,
            disable_local_templates=True,
        )

        self.mock_llm_class.assert_called_with(
            model="qwen3.5-plus",
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
        self.mock_error_learner_class.assert_called_with(
            enable_rag=True,
            rag_max_examples=3,
            rag_similarity_threshold=0.1,
            rag_case_store_path="evals/rag_cases_thesis40_frozen.json",
            rag_read_only=True,
        )
        self.assertTrue(agent.disable_local_templates)

    def test_disable_local_templates_forces_llm_generation(self):
        self.mock_llm.is_local = True
        agent = OctaveAIAgent(octave_startup=False, enable_rag=False, disable_local_templates=True)

        with patch("src.octagent.build_local_template", return_value="x = 99;") as template:
            code = agent.generate_octave_code("simulate a known local template task")

        template.assert_not_called()
        self.assertIn("x = 1", code)

    def test_validate_syntax_no_errors(self):
        self.agent.octave_code = "x = 1;"
        self.mock_octave.validate_code.return_value = ["No issues found."]

        self.assertEqual(self.agent.validate_syntax(), [])
        self.mock_octave.validate_code.assert_called_once_with("x = 1;")

    def test_execute_simulation_success(self):
        self.agent.octave_code = "disp('ok');"
        self.agent._last_prompt = "print ok"

        result = self.agent.execute_simulation()

        self.assertEqual(result, "Success")
        self.assertEqual(self.agent.simulation_results, {"success": True})
        self.mock_octave.execute_code.assert_called_once_with(
            self.agent.octave_code, progress_callback=None
        )
        self.mock_error_learner.learn_generation_case.assert_called_once_with(
            "print ok", "disp('ok');"
        )

    def test_execute_simulation_failure_without_auto_fix(self):
        self.agent.octave_code = "broken"
        self.agent._last_prompt = "broken task"
        self.mock_octave.execute_code.return_value = (
            "Failure",
            {"success": False, "error": "Runtime error"},
        )

        result = self.agent.execute_simulation(auto_fix=False)

        self.assertEqual(result, "Failure")
        self.mock_llm.fix_code.assert_not_called()
        self.mock_error_learner.learn_generation_case.assert_not_called()

    def test_fix_code_with_llm_queues_learning_until_execution_success(self):
        self.agent.octave_code = "x = ;"

        fixed_code = self.agent.fix_code_with_llm(["parse error"])

        self.assertIn("x = 2", fixed_code)
        self.mock_llm.fix_code.assert_called_once()
        self.mock_error_learner.learn_from_error.assert_not_called()

        result = self.agent.execute_simulation()

        self.assertEqual(result, "Success")
        self.mock_error_learner.learn_from_error.assert_called_once_with(
            "parse error",
            "% Fixed Octave code\nx = 2;",
            "x = ;",
            "",
            verified_success=True,
            execution_passed=True,
        )


if __name__ == "__main__":
    unittest.main()
