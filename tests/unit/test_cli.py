import os
import subprocess
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from src.cli import (
    DEFAULT_CLOUD_BASE_URL,
    DEFAULT_LOCAL_BASE_URL,
    _base_url_for_model,
    _detached_octave_popen_kwargs,
    _find_octave_gui_executable,
    _launch_octave_gui,
    cli,
    main,
)


@pytest.fixture
def runner():
    return CliRunner()


def _mock_octave_agent(code="disp('Hello World');"):
    agent = MagicMock()
    agent.octave.is_available = True
    agent.octave_code = code
    agent.simulation_results = {"success": True, "figure": "figure.png"}
    agent.generate_octave_code.return_value = code
    agent.execute_simulation.return_value = "Executed"
    return agent


def test_cloud_menu_model_uses_dashscope_even_with_local_env():
    with patch.dict(
        os.environ,
        {"OPENAI_BASE_URL": "http://localhost:11434/v1"},
        clear=True,
    ):
        assert _base_url_for_model("qwen3.5-plus") == DEFAULT_CLOUD_BASE_URL


def test_cloud_menu_model_uses_cloud_env_base_url():
    with patch.dict(
        os.environ,
        {"CLOUD_BASE_URL": "https://cloud.example.test/v1"},
        clear=True,
    ):
        assert _base_url_for_model("qwen3.5-plus") == "https://cloud.example.test/v1"


def test_local_menu_model_uses_ollama():
    with patch.dict(os.environ, {}, clear=True):
        assert _base_url_for_model("phi3-mini-octave:latest") == DEFAULT_LOCAL_BASE_URL


def test_local_menu_model_uses_local_env_base_url():
    with patch.dict(
        os.environ,
        {"LOCAL_BASE_URL": "http://127.0.0.1:1234/v1"},
        clear=True,
    ):
        assert _base_url_for_model("phi3-mini-octave:latest") == "http://127.0.0.1:1234/v1"


@patch("src.cli.click.prompt", side_effect=["mass-spring system", 6])
@patch("src.cli.OctaveAIAgent")
def test_interactive_cloud_model_initializes_with_dashscope(
    mock_agent_class, _prompt_mock, runner
):
    mock_agent_class.return_value = _mock_octave_agent()

    with patch.dict(os.environ, {}, clear=True):
        result = runner.invoke(
            cli, ["interactive", "--no-octave", "--model", "qwen3.5-plus"]
        )

    assert result.exit_code == 0
    _, kwargs = mock_agent_class.call_args
    assert kwargs["model"] == "qwen3.5-plus"
    assert kwargs["base_url"] == DEFAULT_CLOUD_BASE_URL


@patch("src.cli.get_ollama_models", return_value=["phi3-mini-octave:latest"])
@patch("src.cli.LLMInterface")
@patch("src.cli.click.prompt", side_effect=["mass-spring system", 5, 1, 6])
@patch("src.cli.OctaveAIAgent")
def test_switch_to_cloud_model_reinitializes_with_dashscope(
    mock_agent_class, _prompt_mock, mock_llm_class, _models_mock, runner
):
    mock_agent_class.return_value = _mock_octave_agent()

    with patch.dict(os.environ, {}, clear=True):
        result = runner.invoke(
            cli, ["interactive", "--no-octave", "--model", "phi3-mini-octave:latest"]
        )

    assert result.exit_code == 0
    mock_llm_class.assert_called_once_with(
        model="qwen3.5-plus",
        base_url=DEFAULT_CLOUD_BASE_URL,
    )


@patch("src.cli.get_ollama_models", return_value=["phi3-mini-octave:latest"])
@patch("src.cli.LLMInterface")
@patch("src.cli.click.prompt", side_effect=["mass-spring system", 5, 9, 6])
@patch("src.cli.OctaveAIAgent")
def test_switch_to_local_model_reinitializes_with_ollama(
    mock_agent_class, _prompt_mock, mock_llm_class, _models_mock, runner
):
    mock_agent_class.return_value = _mock_octave_agent()

    with patch.dict(os.environ, {}, clear=True):
        result = runner.invoke(
            cli, ["interactive", "--no-octave", "--model", "qwen3.5-plus"]
        )

    assert result.exit_code == 0
    mock_llm_class.assert_called_once_with(
        model="phi3-mini-octave:latest",
        base_url=DEFAULT_LOCAL_BASE_URL,
    )


@patch.dict(os.environ, {}, clear=True)
@patch("src.cli.load_dotenv")
@patch("src.cli.cli")
def test_main_allows_interactive_model_selection_without_api_key(mock_cli, _load):
    main()

    mock_cli.assert_called()


@patch.dict(os.environ, {"OPENAI_MODEL": "qwen3.5-plus"}, clear=True)
@patch("src.cli.load_dotenv")
@patch("src.cli.cli")
def test_main_allows_cloud_model_without_api_key_until_model_initialization(mock_cli, _load):
    main()

    mock_cli.assert_called()


@patch.dict(os.environ, {"OPENAI_MODEL": "phi3:mini"}, clear=True)
@patch("src.cli.load_dotenv")
@patch("src.cli.cli")
def test_main_allows_local_model_without_api_key(mock_cli, _load):
    main()

    mock_cli.assert_called()


@patch("src.cli.OctaveAIAgent")
def test_execute_command(mock_agent_class, runner):
    agent = _mock_octave_agent()
    mock_agent_class.return_value = agent

    with runner.isolated_filesystem():
        filepath = "test.m"
        with open(filepath, "w", encoding="utf-8") as f:
            f.write("disp('test');")

        result = runner.invoke(cli, ["execute", filepath])

    assert result.exit_code == 0
    assert "Executed" in result.output
    assert "disp('test');" in agent.octave_code


def test_execute_missing_file(runner):
    result = runner.invoke(cli, ["execute", "missing.m"])

    assert result.exit_code != 0
    assert "Error" in result.output


@patch("src.cli.logger")
@patch("src.cli.interactive")
def test_cli_options_log_levels(_interactive, logger_mock, runner):
    runner.invoke(cli, ["--quiet"])
    logger_mock.set_level.assert_called()

    runner.invoke(cli, ["-v"])
    logger_mock.set_level.assert_called()

    runner.invoke(cli, ["-vv"])
    logger_mock.set_level.assert_called()


@patch("src.cli.click.prompt", side_effect=["mass-spring system", 2, "add damping", 6])
@patch("src.cli.OctaveAIAgent")
def test_modify_code_flow(mock_agent_class, _prompt_mock, runner):
    agent = _mock_octave_agent(code="new code")
    mock_agent_class.return_value = agent

    result = runner.invoke(
        cli, ["interactive", "--no-octave", "--model", "test-model"]
    )

    assert result.exit_code == 0
    assert "new code" in result.output
    assert agent.generate_octave_code.call_count == 2


@patch("src.cli.click.prompt", side_effect=["mass-spring system", 3, "saved_code.m", 6])
@patch("src.cli.OctaveAIAgent")
def test_save_code(mock_agent_class, _prompt_mock, runner, tmp_path):
    agent = _mock_octave_agent(code="disp('save');")
    mock_agent_class.return_value = agent
    code_dir = tmp_path / "code"
    fig_dir = tmp_path / "figures"
    code_dir.mkdir()
    fig_dir.mkdir()

    with patch("src.cli._get_output_dirs", return_value=(code_dir, fig_dir)):
        result = runner.invoke(
            cli, ["interactive", "--no-octave", "--model", "test-model"]
        )

    saved_file = code_dir / "saved_code.m"
    assert result.exit_code == 0
    assert saved_file.exists()
    assert "disp" in saved_file.read_text(encoding="utf-8")


def test_find_octave_gui_prefers_gui_executable():
    def fake_which(command):
        if command == "octave-gui":
            return r"C:\Octave\bin\octave-gui.exe"
        if command == "octave":
            return r"C:\Octave\bin\octave.exe"
        return None

    with patch("src.cli.shutil.which", side_effect=fake_which):
        with patch("src.cli.pathlib.Path.exists", return_value=True):
            assert _find_octave_gui_executable().endswith("octave-gui.exe")


def test_detached_octave_popen_kwargs_detach_stdio():
    kwargs = _detached_octave_popen_kwargs(r"C:\Octave\bin\octave-gui.exe")

    assert kwargs["stdin"] is subprocess.DEVNULL
    assert kwargs["stdout"] is subprocess.DEVNULL
    assert kwargs["stderr"] is subprocess.DEVNULL
    assert kwargs["close_fds"] is True


def test_launch_octave_gui_uses_detached_popen(tmp_path):
    agent = _mock_octave_agent(code="disp('gui');")
    code_dir = tmp_path / "code"
    fig_dir = tmp_path / "figures"
    code_dir.mkdir()
    fig_dir.mkdir()

    with patch("src.cli.click.prompt", return_value="gui_test.m"):
        with patch("src.cli._find_octave_gui_executable", return_value=r"C:\Octave\bin\octave-gui.exe"):
            with patch("src.cli.subprocess.Popen") as popen_mock:
                _launch_octave_gui(agent, code_dir, fig_dir)

    assert (code_dir / "gui_test.m").exists()
    process_args, kwargs = popen_mock.call_args
    octave_cmd = process_args[0]
    octave_eval = octave_cmd[octave_cmd.index("--eval") + 1]

    assert "graphics_toolkit('qt')" in octave_eval
    assert "graphics_toolkit('fltk')" in octave_eval
    assert "set(0, 'defaultfigurevisible', 'on')" in octave_eval
    assert "figs = findall(0, 'Type', 'Figure')" in octave_eval
    assert "print(gcf, '-dpng', save_path)" in octave_eval
    assert "while ~isempty(findall(0, 'Type', 'Figure'))" in octave_eval
    assert "Close all figure windows to finish preview." in octave_eval
    assert kwargs["stdin"] is subprocess.DEVNULL
    assert kwargs["stdout"] is subprocess.DEVNULL
    assert kwargs["stderr"] is subprocess.DEVNULL
