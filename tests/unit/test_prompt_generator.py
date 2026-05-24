import os
import tempfile
import unittest
from pathlib import Path

from src.utils.prompt_generator import generate_prompt


class TestPromptGenerator(unittest.TestCase):
    def test_generate_prompt_creates_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            test_path = Path(tmp) / ".test_octave_ai_prompt"

            content = generate_prompt(str(test_path))

            self.assertTrue(test_path.exists())
            self.assertEqual(content, test_path.read_text(encoding="utf-8"))
            self.assertIn("GNU Octave simulation expert. STRICT RULES:", content)

    def test_generate_prompt_default_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            old_cwd = os.getcwd()
            try:
                os.chdir(tmp)

                content = generate_prompt()
                default_file = Path(".octave_ai_prompt")

                self.assertTrue(default_file.exists())
                self.assertEqual(content, default_file.read_text(encoding="utf-8"))
            finally:
                os.chdir(old_cwd)


if __name__ == "__main__":
    unittest.main()
