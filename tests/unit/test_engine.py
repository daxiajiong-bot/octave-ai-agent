import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.octengine import OctaveEngine


class TestOctaveEngine(unittest.TestCase):
    def test_start_engine_success(self):
        mock_session = MagicMock()
        mock_session.eval.return_value = "11.1.0"
        mock_oct2py = MagicMock()
        mock_oct2py.Oct2Py.return_value = mock_session

        with patch.dict(sys.modules, {"oct2py": mock_oct2py}):
            with patch("src.octengine.OCT2PY_AVAILABLE", True):
                engine = OctaveEngine(startup=True)

        self.assertTrue(engine.is_available)
        self.assertIs(engine.eng, mock_session)

    def test_validate_code_no_engine(self):
        engine = OctaveEngine(startup=False)

        self.assertEqual(
            engine.validate_code("code"),
            ["Octave Engine not available."],
        )

    def test_validate_code_empty(self):
        engine = OctaveEngine(startup=False)
        engine.is_available = True
        engine.eng = MagicMock()

        self.assertEqual(engine.validate_code(""), ["No code to validate."])

    def test_validate_code_success(self):
        engine = OctaveEngine(startup=False)
        engine.is_available = True
        engine.eng = MagicMock()

        with tempfile.TemporaryDirectory() as tmp:
            with patch("tempfile.gettempdir", return_value=tmp):
                result = engine.validate_code("disp('hi');")

        self.assertEqual(result, ["No issues found."])
        engine.eng.source.assert_called_once()

    def test_validate_code_parse_error(self):
        engine = OctaveEngine(startup=False)
        engine.is_available = True
        engine.eng = MagicMock()
        engine.eng.source.side_effect = Exception("parse error")

        with tempfile.TemporaryDirectory() as tmp:
            with patch("tempfile.gettempdir", return_value=tmp):
                result = engine.validate_code("x = ;")

        self.assertIn("Syntax Error:", result[0])

    def test_clean_ascii(self):
        self.assertEqual(OctaveEngine._clean_ascii("café"), "cafe")

    def test_execute_code_no_engine(self):
        engine = OctaveEngine(startup=False)

        msg, res = engine.execute_code("code")

        self.assertFalse(res["success"])
        self.assertIn("not available", res["error"])
        self.assertIn("not available", msg)

    def test_execute_code_no_code(self):
        engine = OctaveEngine(startup=False)
        engine.is_available = True
        engine.eng = MagicMock()

        msg, res = engine.execute_code("")

        self.assertFalse(res["success"])
        self.assertIn("No code", msg)

    def test_execute_code_success(self):
        engine = OctaveEngine(startup=False)
        engine.is_available = True
        engine.eng = MagicMock()
        engine.eng.eval.return_value = ""
        engine.eng.pull.side_effect = ["", 0.1]

        msg, res = engine.execute_code("disp('hi');")

        self.assertTrue(res["success"])
        self.assertIn("Simulation executed successfully", msg)
        self.assertIn("script_path", res)
        self.assertIn("metadata", res)

    def test_execute_code_octave_error_message(self):
        engine = OctaveEngine(startup=False)
        engine.is_available = True
        engine.eng = MagicMock()
        engine.eng.eval.return_value = ""
        engine.eng.pull.side_effect = ["boom", 0.1]

        msg, res = engine.execute_code("error('boom');")

        self.assertFalse(res["success"])
        self.assertEqual(res["error"], "boom")
        self.assertIn("boom", msg)

    def test_execute_code_blocks_unsafe_commands(self):
        engine = OctaveEngine(startup=False)
        engine.is_available = True
        engine.eng = MagicMock()

        msg, res = engine.execute_code("system('dir');")

        self.assertFalse(res["success"])
        self.assertTrue(res["blocked_safety"])
        self.assertIn("safety", msg.lower())
        engine.eng.eval.assert_not_called()

    def test_shutdown(self):
        engine = OctaveEngine(startup=False)
        engine.is_available = True
        mock_eng = MagicMock()
        engine.eng = mock_eng

        engine.shutdown()

        mock_eng.exit.assert_called_once()
        self.assertFalse(engine.is_available)


if __name__ == "__main__":
    unittest.main()
