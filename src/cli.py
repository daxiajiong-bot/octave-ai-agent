# pragma: no cover

"""
Command-line interface for the Octave AI Agent.
Optimized to align with OctaveAIAgent v2 (auto_fix, clear_history, run pipeline).
"""

import os
import sys
import time
import pathlib
import subprocess
import shutil
from typing import Optional, Tuple

import click
from dotenv import load_dotenv

from .octagent import OctaveAIAgent
from .llm import LLMInterface
from .utils.prompt_generator import generate_prompt
from .utils.logger import logger, LogLevel


# ---------------------------------------------------------------------------
# Model lists
# ---------------------------------------------------------------------------

AVAILABLE_CLOUD_MODELS = [
    # 这里先放常用云端模型，菜单里按这个顺序展示。
    "qwen3.5-plus",
    "qwen3-max-2026-01-23",
    "qwen3-coder-next",
    "qwen3-coder-plus",
    "MiniMax-M2.5",
    "glm-5",
    "glm-4.7",
    "kimi-k2.5",
]

DEFAULT_CLOUD_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_LOCAL_BASE_URL = "http://localhost:11434/v1"


def get_ollama_models() -> list:
    """Query the local Ollama API for installed models."""
    import urllib.request
    import json

    base_url = _env_first("LOCAL_BASE_URL", "OLLAMA_BASE_URL", "OPENAI_BASE_URL")
    tags_url = _ollama_tags_url(base_url or DEFAULT_LOCAL_BASE_URL)

    try:
        # Ollama 的 tags API 和 OpenAI-compatible /v1 endpoint 不同。
        with urllib.request.urlopen(tags_url, timeout=5) as resp:
            data = json.loads(resp.read().decode())
            return [m["name"] for m in data.get("models", [])]
    except Exception:
        # 本地没开 Ollama 时不要打断 CLI，菜单里显示 none 就行。
        return []


def _env_first(*names: str) -> Optional[str]:
    """Return the first non-empty environment variable from names."""
    for name in names:
        value = os.getenv(name)
        if value and value.strip():
            return value.strip()
    return None


def _ollama_tags_url(base_url: str) -> str:
    """Convert an Ollama OpenAI-compatible base URL to the native tags URL."""
    normalized = base_url.strip().rstrip("/")
    if normalized.endswith("/v1"):
        normalized = normalized[:-3]
    return f"{normalized}/api/tags"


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


def _is_cloud_model(model: Optional[str]) -> bool:
    """Return whether a model name belongs to the built-in cloud model menu."""
    return bool(model) and model in AVAILABLE_CLOUD_MODELS


def _cloud_base_url() -> str:
    """
    Return the configured cloud OpenAI-compatible base URL.

    CLOUD_BASE_URL is preferred. OPENAI_BASE_URL is kept as a compatibility
    fallback for existing .env files.
    """
    base_url = _env_first("CLOUD_BASE_URL", "DASHSCOPE_BASE_URL")
    if base_url:
        return base_url
    legacy = _env_first("OPENAI_BASE_URL")
    if legacy and not _is_local_base_url(legacy):
        return legacy
    return DEFAULT_CLOUD_BASE_URL


def _local_base_url() -> str:
    """
    Return the configured local OpenAI-compatible base URL.

    LOCAL_BASE_URL/OLLAMA_BASE_URL are preferred. OPENAI_BASE_URL is used only
    when it already points to a local endpoint.
    """
    base_url = _env_first("LOCAL_BASE_URL", "OLLAMA_BASE_URL")
    if base_url:
        return base_url
    legacy = _env_first("OPENAI_BASE_URL")
    if _is_local_base_url(legacy):
        return legacy
    return DEFAULT_LOCAL_BASE_URL


def _base_url_for_model(model: Optional[str]) -> Optional[str]:
    """Choose the matching OpenAI-compatible endpoint for a selected model."""
    if _is_cloud_model(model):
        return _cloud_base_url()
    if model:
        return _local_base_url()
    return None


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _get_output_dirs() -> Tuple[pathlib.Path, pathlib.Path]:
    """Return (output/code, output/figures) paths, creating them if needed."""
    project_root = pathlib.Path(__file__).parent.parent
    code_dir = project_root / "output" / "code"
    fig_dir = project_root / "output" / "figures"
    # 运行前兜底创建目录，后面保存代码和图片时就不用重复判断。
    code_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    return code_dir, fig_dir


def _select_model(current: Optional[str] = None) -> str:
    """
    Interactive model selection menu.
    Returns the chosen model name.
    """
    ollama_models = get_ollama_models()

    # 云端模型和本地模型放在同一个菜单里，用户切换时不需要记模型名。
    click.echo("\n 📦 Select a model:")
    click.echo("-" * 50)
    click.echo("     0. Keep current / use default (qwen3.5-plus)")
    click.echo(" ☁️  Cloud Models:")
    for i, m in enumerate(AVAILABLE_CLOUD_MODELS, 1):
        tag = " (current)" if m == current else (
            " (default)" if m == "qwen3.5-plus" else ""
        )
        click.echo(f"     {i}. {m}{tag}")

    if ollama_models:
        click.echo("-" * 50)
        click.echo(" 🏠 Local Models (Ollama):")
        for i, m in enumerate(ollama_models, 1):
            tag = " (current)" if m == current else ""
            click.echo(f"     {i + len(AVAILABLE_CLOUD_MODELS)}. {m}{tag}")
    else:
        click.echo("-" * 50)
        click.echo(" 🏠 Local Models (Ollama): none installed")
        click.echo("     https://ollama.com/download")

    click.echo("-" * 50)
    choice = click.prompt("Enter model number", type=int, default=0)

    if choice == 0:
        return current or "qwen3.5-plus"
    if 1 <= choice <= len(AVAILABLE_CLOUD_MODELS):
        return AVAILABLE_CLOUD_MODELS[choice - 1]
    offset = len(AVAILABLE_CLOUD_MODELS)
    if ollama_models and offset < choice <= offset + len(ollama_models):
        return ollama_models[choice - offset - 1]

    click.echo("Invalid choice — keeping default.")
    # 输错编号时保持可继续运行，不强制用户重新走一遍菜单。
    return current or "qwen3.5-plus"


def _generate_and_show(agent: OctaveAIAgent, prompt: str) -> str:
    """
    Run generate_octave_code, update conversation history, and print the result.
    Extracted to avoid duplicating this block in action==1 and action==4.

    Returns the generated code string.
    """
    # 统一入口：生成、写入历史、打印结果都放这里，避免交互菜单里散落重复逻辑。
    agent.add_message("user", prompt)
    logger.info("Generating Octave code...")

    code = agent.generate_octave_code(prompt)

    agent.add_message(
        "assistant",
        f"Generated Octave code:\n\n```octave\n{code}\n```",
    )
    click.echo("\n" + "-" * 50)
    click.echo("Octave code generated:")
    click.echo("-" * 50)
    click.echo(code)
    click.echo("-" * 50)
    return code


def _find_octave_gui_executable() -> Optional[str]:
    """Find an Octave executable suitable for visible GUI launches."""
    env_path = os.getenv("OCTAVE_GUI_EXE")
    candidates = []
    if env_path:
        # 环境变量优先，方便 Windows 上手动指定 octave-gui.exe。
        candidates.append(env_path)

    for command in ("octave-gui", "octave"):
        found = shutil.which(command)
        if found:
            path = pathlib.Path(found)
            if path.name.lower() == "octave.exe":
                # 如果 PATH 里只有 octave.exe，顺手试一下同目录的 octave-gui.exe。
                candidates.append(str(path.with_name("octave-gui.exe")))
            candidates.append(str(path))

    seen = set()
    for candidate in candidates:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        if pathlib.Path(candidate).exists():
            return candidate
    return None


def _detached_octave_popen_kwargs(octave_exe: str) -> dict:
    """Build Popen kwargs that keep Octave from attaching to this terminal."""
    # 子进程输出直接丢掉，避免 Octave GUI 把当前命令行卡住。
    kwargs = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }

    if os.name == "nt":
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        exe_name = pathlib.Path(octave_exe).name.lower()
        if exe_name.startswith("octave-gui"):
            # GUI 版本可以完全脱离当前控制台。
            flags |= getattr(subprocess, "DETACHED_PROCESS", 0)
        else:
            # 纯 octave.exe 需要新控制台，不然容易占着当前交互窗口。
            flags |= getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
        kwargs["creationflags"] = flags

    return kwargs


def _launch_octave_gui(agent: OctaveAIAgent, code_dir: pathlib.Path, fig_dir: pathlib.Path) -> None:
    """
    Save current code to a .m file and open it in the Octave GUI.
    Fixes the double-Popen bug in the original: only one subprocess is launched.
    """
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    default_name = f"octave_gui_{timestamp}.m"
    filepath = click.prompt("Save code to file", default=default_name)
    if not filepath.endswith(".m"):
        filepath += ".m"

    full_path = code_dir / filepath
    # GUI 模式先落盘，再让 Octave 在代码目录里执行，路径比较稳定。
    full_path.write_text(agent.octave_code, encoding="utf-8")
    logger.info(f"Code saved to {full_path}")

    octave_exe = _find_octave_gui_executable()
    if not octave_exe:
        click.echo(
            "❌ Octave not found. Add octave-gui/octave to PATH or set OCTAVE_GUI_EXE."
        )
        return

    script_name = pathlib.Path(filepath).stem
    # Single, clean eval script — no conflicting flags
    # 这里用一段 eval 脚本包住执行和存图逻辑，避免用户脚本里自己处理路径。
    octave_eval = f"""
cd('{code_dir.as_posix()}');
try
    graphics_toolkit('qt');
catch
    try
        graphics_toolkit('fltk');
    catch
    end
end
try
    set(0, 'defaultfigurevisible', 'on');
catch
end
{script_name};
figs = findall(0, 'Type', 'Figure');
if ~isempty(figs)
    drawnow;
    ts = datestr(now, 'yyyymmdd_HHMMSS');
    save_path = fullfile('{fig_dir.as_posix()}', sprintf('figure_%s.png', ts));
    print(gcf, '-dpng', save_path);
    disp(['Figure saved: ', save_path]);
    disp('Close all figure windows to finish preview.');
    while ~isempty(findall(0, 'Type', 'Figure'))
        pause(0.2);
        drawnow;
    end
end
"""
    try:
        # --persist keeps the GUI open after the script finishes
        subprocess.Popen(
            [octave_exe, "--persist", "--eval", octave_eval],
            **_detached_octave_popen_kwargs(octave_exe),
        )
        click.echo("✅ Octave launched as a detached GUI process.")
        click.echo(f"📁 Code: {full_path}")
        click.echo(f"📊 Figures will be saved to: {fig_dir}")
    except Exception as e:
        logger.error(f"Failed to launch Octave GUI: {e}")
        click.echo(f"❌ Failed to launch Octave: {e}")


def _run_background(agent: OctaveAIAgent) -> None:
    """
    Execute via oct2py (background mode).
    auto_fix=False here because the CLI handles the fix prompt manually,
    giving the user control over whether to attempt a fix.
    """
    if not agent.octave.is_available:
        click.echo("❌ Octave Engine not available.")
        return

    click.echo("\n💡 Running in background mode...")
    click.echo("📊 Figures will be saved to: output/figures/")

    # Disable auto_fix so we can show the user the error and ask first
    # 交互模式下先把错误给用户看，再决定是否自动修复。
    result = agent.execute_simulation(auto_fix=False)
    click.echo(f"\n{result}\n")

    if agent.simulation_results.get("success"):
        fig = agent.simulation_results.get("figure")
        if fig:
            click.echo(f"📊 Figure saved to: {fig}")
        else:
            click.echo("💡 No figure was created.")
        return

    # Execution failed — ask the user before fixing
    error_msg = agent.simulation_results.get("error", "Unknown error")
    logger.error(f"Simulation error: {error_msg}")
    click.echo(f"⚠️  Error: {error_msg}")

    if click.confirm("\nAttempt to fix execution issues automatically?"):
        # Delegate to the agent's built-in fix-and-retry loop
        # 复用 agent 内部的修复重试流程，避免 CLI 自己维护一套状态。
        fixed_result = agent._fix_and_retry(error_msg)
        click.echo("\nUpdated code:")
        click.echo("-" * 50)
        click.echo(agent.octave_code)
        click.echo("-" * 50)
        click.echo(f"\n{fixed_result}")


# ---------------------------------------------------------------------------
# CLI commands
# ---------------------------------------------------------------------------

@click.group(invoke_without_command=True)
@click.option("--octave/--no-octave", default=True,
              help="Whether to start GNU Octave engine.")
@click.option("--verbose", "-v", count=True,
              help="Increase verbosity (-v = INFO, -vv = DEBUG).")
@click.option("--quiet", "-q", is_flag=True,
              help="Only show warnings and errors.")
@click.pass_context
def cli(ctx, octave, verbose, quiet):
    """GNU Octave AI Agent — generate and execute Octave simulations with AI."""
    ctx.ensure_object(dict)
    # start_time 放在 click context 里，退出时可以统一统计本次会话耗时。
    ctx.obj["start_time"] = time.time()

    # quiet 优先级最高，其次 -vv 打开调试日志。
    if quiet:
        logger.set_level(LogLevel.WARNING.value)
    elif verbose >= 2:
        logger.set_level(LogLevel.DEBUG.value)
        logger.debug("Debug mode activated")
    else:
        logger.set_level(LogLevel.INFO.value)

    if ctx.invoked_subcommand is None:
        ctx.invoke(interactive, octave=octave)


@cli.command()
def generate_prompt_cmd():
    """Generate a default .octave_ai_prompt file."""
    prompt_path = pathlib.Path.cwd() / ".octave_ai_prompt"
    if prompt_path.exists() and not click.confirm(f"{prompt_path} exists. Overwrite?"):
        logger.warning("Prompt generation aborted.")
        return
    try:
        generate_prompt(str(prompt_path))
        logger.success(f".octave_ai_prompt created at: {prompt_path}")
    except Exception as e:
        logger.error(f"Failed to write prompt file: {e}")


@cli.command()
@click.option("--octave/--no-octave", default=True)
@click.option("--model", "-m", default=None,
              help="LLM model name (e.g. phi3:mini, qwen3.5-plus).")
def interactive(octave: bool, model: str):
    """Run an interactive session with the Octave AI Agent."""
    if logger.logger.level <= LogLevel.INFO.value:
        click.echo("\n" + "=" * 50)
        click.echo(" 🚀 GNU Octave AI Agent")
        click.echo("=" * 50)

    # Model selection
    if model is None:
        # 没有从命令行指定模型时，给用户一个可视化选择。
        model = _select_model()
        click.echo(f" ✅ Selected model: {model}")

    if logger.logger.level <= LogLevel.INFO.value:
        click.echo(f" 📦 Model: {model}")

    # Agent init
    try:
        # Agent 内部会初始化 LLM、Octave 引擎和错误学习模块。
        base_url = _base_url_for_model(model)
        agent = OctaveAIAgent(
            octave_startup=octave,
            model=model,
            base_url=base_url,
        )
        if octave and not agent.octave.is_available:
            logger.warning("Octave engine not available — code generation mode only.")
    except Exception as e:
        logger.critical(f"Failed to initialize OctaveAIAgent: {e}")
        sys.exit(1)

    code_dir, fig_dir = _get_output_dirs()

    # First prompt
    # 先生成一版代码，再进入后续执行/修改/保存循环。
    click.echo("\nDescribe the simulation ODE you would like to generate.")
    click.echo("Example: 'A mass-spring system with damping'")
    user_prompt = click.prompt("\nDescribe the simulation ODE")
    _generate_and_show(agent, user_prompt)

    # ---------------------------------------------------------------------------
    # Main interactive loop
    # ---------------------------------------------------------------------------
    while True:
        click.echo("\nWhat would you like to do?")
        choices = [
            "1. Execute simulation",
            "2. Modify / improve the code",
            "3. Save code to file",
            "4. Start new task",
            "5. Switch model",
            "6. Exit",
        ]
        for c in choices:
            click.echo(c)

        action = click.prompt("Choose an option", type=int, default=6)

        # --- Execute ---
        if action == 1:
            # GUI 模式适合看窗口，background 模式适合自动保存结果和错误信息。
            exec_choice = click.prompt(
                "\n1. Launch Octave GUI  /  2. Run in background",
                type=int, default=1,
            )
            if exec_choice == 1:
                _launch_octave_gui(agent, code_dir, fig_dir)
            else:
                _run_background(agent)

        # --- Modify ---
        elif action == 2:
            # 修改请求仍然走生成入口，保留对话上下文由 agent 决定。
            improvement = click.prompt("\nHow would you like to modify / improve the code?")
            _generate_and_show(agent, improvement)

        # --- Save ---
        elif action == 3:
            # 普通保存只写 .m 文件，不自动执行。
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filepath = click.prompt("Filename", default=f"octave_{timestamp}.m")
            if not filepath.endswith(".m"):
                filepath += ".m"
            full_path = code_dir / filepath
            try:
                full_path.write_text(agent.octave_code, encoding="utf-8")
                logger.success(f"Code saved to {full_path}")
                click.echo(f"✅ Saved to: output/code/{filepath}")
            except Exception as e:
                logger.error(f"Failed to save: {e}")
                click.echo(f"❌ Failed to save: {e}")

        # --- New task ---
        elif action == 4:
            click.echo("\n" + "=" * 50)
            click.echo("🔄 Starting new task")
            click.echo("=" * 50)

            # Use clear_history() instead of manually zeroing fields
            # 新任务要清空历史和上一次运行结果，避免模型混入旧题目。
            agent.clear_history()
            agent.octave_code = ""
            agent.syntax_results = []
            agent.simulation_results = {}

            click.echo("\nDescribe the new simulation ODE.")
            new_prompt = click.prompt("\nDescribe the simulation ODE")
            _generate_and_show(agent, new_prompt)

        # --- Switch model ---
        elif action == 5:
            # 切模型只替换 LLM 接口，当前已生成代码仍然保留。
            new_model = _select_model(current=model)
            if new_model != model:
                try:
                    agent.llm = LLMInterface(
                        model=new_model,
                        base_url=_base_url_for_model(new_model),
                    )
                    model = new_model
                    click.echo(f"✅ Switched to: {model}")
                    logger.info(f"Model switched to: {model}")
                except Exception as e:
                    click.echo(f"❌ Failed to switch: {e}")
                    logger.error(f"Model switch failed: {e}")
            else:
                click.echo(f"✅ Keeping: {model}")

        # --- Exit ---
        elif action == 6:
            if octave and agent.octave.is_available:
                click.echo("\nShutting down Octave engine...")
                agent.octave.shutdown()
            elapsed = time.time() - click.get_current_context().obj["start_time"]
            logger.info(f"Session completed in {elapsed:.2f}s")
            click.echo("\nThank you for using GNU Octave AI Agent!")
            break

        else:
            click.echo("Invalid choice. Please try again.")


@cli.command()
@click.argument("filepath", type=click.Path(exists=True))
def execute(filepath: str):
    """Execute an existing Octave .m file."""
    logger.info(f"Executing: {filepath}")
    try:
        # execute 命令是非交互入口，直接启动完整 agent。
        agent = OctaveAIAgent()
    except Exception as e:
        logger.critical(f"Failed to init agent: {e}")
        sys.exit(1)

    if not agent.octave.is_available:
        click.echo("❌ Octave engine not available.")
        sys.exit(1)

    try:
        # 用户传进来的 .m 文件作为当前代码，后面执行失败可自动修。
        agent.octave_code = pathlib.Path(filepath).read_text(encoding="utf-8")
    except Exception as e:
        click.echo(f"❌ Failed to read file: {e}")
        sys.exit(1)

    click.echo(f"\nExecuting {filepath}...")
    # auto_fix=True so a broken file gets one repair attempt automatically
    result = agent.execute_simulation(auto_fix=True)
    click.echo(f"\n{result}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    """Main entry point."""
    # Load .env from project root
    # 这里固定从项目根目录读 .env，避免从别的工作目录启动时读错配置。
    project_root = pathlib.Path(__file__).parent.parent
    env_file = project_root / ".env"
    load_dotenv(dotenv_path=env_file if env_file.exists() else None)

    ctx_obj = {"start_time": time.time()}
    try:
        cli(obj=ctx_obj)
    except Exception as e:
        logger.critical(f"Unhandled exception: {e}")
        click.echo(f"\n❌ Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
