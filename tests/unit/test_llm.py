import os
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

from src.llm import LLMInterface


class TestLLMInterface(unittest.TestCase):
    def setUp(self):
        env = {
            "OPENAI_API_KEY": "test-key",
            "OPENAI_BASE_URL": "https://example.test/v1",
        }
        self.env_patch = patch.dict(os.environ, env, clear=True)
        self.openai_patch = patch("src.llm.OpenAI")
        self.prompt_patch = patch.object(
            LLMInterface,
            "_load_system_prompt",
            return_value="You are an Octave code assistant.",
        )

        self.env_patch.start()
        self.mock_openai = self.openai_patch.start()
        self.prompt_patch.start()

        self.mock_client = MagicMock()
        self.mock_openai.return_value = self.mock_client
        self.llm = LLMInterface(model="qwen3.5-plus")

    def tearDown(self):
        self.prompt_patch.stop()
        self.openai_patch.stop()
        self.env_patch.stop()

    def test_clean_code_removes_markdown(self):
        raw_code = "```octave\nx = 1;\n```"

        self.assertEqual(self.llm._clean_code(raw_code), "x = 1;")

    def test_clean_code_accepts_matlab_fence_for_compatibility(self):
        raw_code = "```matlab\nx = 1;\n```"

        self.assertEqual(self.llm._clean_code(raw_code), "x = 1;")

    def test_generate_code(self):
        mock_response = MagicMock()
        mock_response.choices = [MagicMock(message=MagicMock(content="x = 1;"))]
        self.mock_client.chat.completions.create.return_value = mock_response

        result = self.llm.generate_code(prompt="Create a variable x = 1")

        self.assertIn("x = 1", result)

    def test_fix_code(self):
        mock_response = MagicMock()
        mock_response.choices = [MagicMock(message=MagicMock(content="x = 1;"))]
        self.mock_client.chat.completions.create.return_value = mock_response

        result = self.llm.fix_code("x = ;", ["Missing expression after ="])

        self.assertIn("x = 1", result)

    def test_local_model_uses_dummy_api_key(self):
        with patch.dict(os.environ, {}, clear=True):
            with patch.object(LLMInterface, "_load_system_prompt", return_value="prompt"):
                local_llm = LLMInterface(model="phi3:mini")

        self.assertTrue(local_llm.is_local)

    def test_cloud_model_reads_cloud_env(self):
        with patch.dict(
            os.environ,
            {
                "CLOUD_API_KEY": "cloud-key",
                "CLOUD_BASE_URL": "https://cloud.example.test/v1",
            },
            clear=True,
        ):
            with patch("src.llm.OpenAI") as openai_mock:
                with patch.object(LLMInterface, "_load_system_prompt", return_value="prompt"):
                    cloud_llm = LLMInterface(model="qwen3.5-plus")

        self.assertFalse(cloud_llm.is_local)
        self.assertEqual(cloud_llm.base_url, "https://cloud.example.test/v1")
        openai_mock.assert_called_once_with(
            api_key="cloud-key",
            base_url="https://cloud.example.test/v1",
        )

    def test_local_model_reads_local_env_without_cloud_key(self):
        with patch.dict(
            os.environ,
            {
                "LOCAL_API_KEY": "local-key",
                "LOCAL_BASE_URL": "http://127.0.0.1:11434/v1",
            },
            clear=True,
        ):
            with patch("src.llm.OpenAI") as openai_mock:
                with patch.object(LLMInterface, "_load_system_prompt", return_value="prompt"):
                    local_llm = LLMInterface(model="phi3:mini")

        self.assertTrue(local_llm.is_local)
        self.assertEqual(local_llm.base_url, "http://127.0.0.1:11434/v1")
        openai_mock.assert_called_once_with(
            api_key="local-key",
            base_url="http://127.0.0.1:11434/v1",
        )

    def test_model_name_is_stored(self):
        self.assertEqual(self.llm.model, "qwen3.5-plus")

    def test_extract_project_skill_guidance(self):
        content = """---
name: "octave-ai-assistant"
description: "Provides Octave code generation and execution capabilities."
---

## Error Handling
- Automatic syntax validation
- Intelligent error fixing with multiple retries

## Best Practices
- Be specific in your prompts for better code generation
- Keep prompts concise for local models with limited context
"""

        guidance = LLMInterface._extract_skill_guidance(
            content,
            Path("skills/octave-ai-assistant/SKILL.md"),
        )

        self.assertIn("PROJECT SKILL: octave-ai-assistant", guidance)
        self.assertIn("Automatic syntax validation", guidance)
        self.assertIn("Keep prompts concise", guidance)

    def test_generate_code_handles_exceptions(self):
        self.mock_client.chat.completions.create.side_effect = Exception("API Error")

        result = self.llm.generate_code("Make x = 1")

        self.assertIn("Error generating code", result)

    def test_fix_code_handles_exceptions(self):
        self.mock_client.chat.completions.create.side_effect = Exception("Fix Error")

        broken_code = "x = ;"
        result = self.llm.fix_code(broken_code, ["Some error"])

        self.assertEqual(result, broken_code)


if __name__ == "__main__":
    unittest.main()
