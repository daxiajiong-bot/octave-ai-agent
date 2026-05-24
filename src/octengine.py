"""
Octave engine interface for the Octave AI Agent.

This module provides functionality to interact with GNU Octave via oct2py,
including code validation (syntax check) and execution.
"""

import hashlib
import json
import os
import pathlib
import re
import tempfile
import time
import unicodedata
from typing import Dict, List, Tuple, Union, Optional, Callable

from .utils.logger import logger

# Try to import oct2py. If not installed, the engine will be unavailable.
try:
    from oct2py import octave

    OCT2PY_AVAILABLE = True
except ImportError:
    OCT2PY_AVAILABLE = False
    logger.warning("oct2py not installed. Octave engine will be unavailable.")


class OctaveEngine:
    """
    Interface to GNU Octave Engine for code validation and execution using oct2py.

    This class handles all interactions with the Octave engine,
    including validating code syntax and executing simulations.
    """

    DANGEROUS_PATTERNS = (
        # 生成代码默认只做仿真，文件系统和 shell 操作先挡住。
        r"(^|\s)delete\s*\(",
        r"(^|\s)rmdir\s*\(",
        r"(^|\s)system\s*\(",
        r"(^|\s)unix\s*\(",
        r"(^|\s)dos\s*\(",
        r"(^|\s)movefile\s*\(",
        r"(^|\s)copyfile\s*\(",
        r"(^|\s)save\s+[-\w]",
        r"(^|\n)\s*!",
    )

    def __init__(self, startup: bool = True):   # 如果用户传 startup=False，对象会被创建，但不会立即连接 Octave。
        """
        Initialize the Octave Engine interface.

        Args:
            startup: Whether to initialize the oct2py connection during initialization.
        """
        logger.debug("Initializing OctaveEngine")
        self.is_available = False   # 设置一个状态标志。初始状态是“不可用”，只有当连接成功建立后，这个值才会被改为 True。
        self.eng = None  # In oct2py, we usually use the global 'octave' object or a session

        if startup:
            self._start_engine()

    def _start_engine(self) -> bool:
        """
        Start/Initialize the Octave connection via oct2py with GUI visible for plots.

        Returns:
            True if the engine started successfully, False otherwise.
        """
        if not OCT2PY_AVAILABLE:
            logger.error("oct2py library is not installed. Please run 'pip install oct2py'.")
            self.is_available = False
            return False

        logger.info("Starting GNU Octave Engine via oct2py")
        try:
            # Import Oct2Py session for better control
            from oct2py import Oct2Py
            
            # Create a session to avoid command prompt
            # 用独立 Oct2Py 会话，后面 shutdown 时也更好收尾。
            self.eng = Oct2Py()
            
            # Prefer gnuplot for oct2py/background execution because it can
            # render PNG files without a visible desktop session. The CLI has
            # a separate GUI launch path for interactive visible windows.
            for toolkit in ("gnuplot", "qt", "fltk"):
                try:
                    # gnuplot 最适合后台保存 PNG；失败再尝试 GUI toolkit。
                    self.eng.eval(f"graphics_toolkit('{toolkit}')")
                    logger.debug(f"Using {toolkit} graphics toolkit")
                    break
                except Exception as toolkit_err:
                    logger.warning(f"Could not set {toolkit} toolkit: {toolkit_err}")
            try:
                self.eng.eval("set(0, 'defaultfigurevisible', 'off')")
                logger.debug("Configured figures for offscreen rendering")
            except Exception as fig_err:
                logger.warning(f"Could not configure offscreen figures: {fig_err}")
            
            # Verify connection
            version = self.eng.eval("version()")
            self.is_available = True
            logger.debug(f"GNU Octave Engine started successfully. Version: {version}")
            return True
        except Exception as e:
            logger.error(f"Error starting GNU Octave Engine: {e}")
            logger.error("Please ensure GNU Octave is installed and added to your system PATH.")
            self.is_available = False
            return False

    def validate_code(self, code: str) -> List[str]:
        """
        Validate Octave code by attempting to parse it.
        Note: Octave does not have a direct equivalent to mlint/checkcode
        accessible via oct2py easily. We use a try-catch parsing approach.

        Args:
            code: Octave code to validate.

        Returns:
            A list of error/warning messages. Empty list or ["No issues found"] if valid.
        """
        logger.info("Validating Octave code syntax")
        # 前置检查与准备
        if not self.is_available:
            logger.warning("Octave Engine not available for validation")
            return ["Octave Engine not available."]

        if not code:
            logger.warning("No code provided for validation")
            return ["No code to validate."]

        # Create a unique identifier for the script
        # 唯一性：使用 hashlib 和当前时间戳生成一个唯一的 8 位 ID，防止多用户或多线程同时验证时文件名冲突。
        unique_id = hashlib.md5(
            (code + str(time.time())).encode()).hexdigest()[:8]
        script_name = f"validate_script_{unique_id}"
        # 获取系统的临时目录。
        temp_dir = tempfile.gettempdir()
        script_path = os.path.join(temp_dir, f"{script_name}.m")

        # Normalize path separators for Octave (Unix style)
        script_path_octave = script_path.replace(os.sep, '/')

        logger.debug(f"Creating temporary script for validation: {script_path}")
        try:
            # 将用户提供的代码字符串写入刚才创建的临时 .m 文件
            with open(script_path, 'w', encoding='utf-8') as f:
                f.write(code)

            # Use Octave's try-catch to check for syntax errors without executing logic heavily
            # We define a function that just loads the script to check syntax
            check_cmd = f"""
            try
                % Attempt to parse the file
                source('{script_path_octave}');
                disp('SYNTAX_OK');
            catch ME
                fprintf('SYNTAX_ERROR: %s\\n', ME.message);
            end
            """

            # Execute the check
            # We capture the output to see if it printed SYNTAX_OK or SYNTAX_ERROR
            # However, oct2py eval returns the last result.
            # A more robust way in oct2py for syntax check is relying on exception handling of eval itself

            try:
                # source 命令会让 Octave 读取并解析文件。
                # 如果代码有语法错误（Syntax Error），Octave 无法解析，
                # oct2py 会捕获到底层抛出的异常，并在 Python 层抛出 Exception。
                self.eng.source(script_path_octave)
                logger.success("No syntax issues found")
                return ["No issues found."]
            except Exception as parse_err:
                err_msg = str(parse_err)
                logger.debug(f"Validation issue detected: {err_msg}")
                # Extract meaningful message if possible
                return [f"Syntax Error: {err_msg}"]

        except Exception as e:
            logger.error(f"Error during code validation setup: {e}")
            return [f"Error during validation: {e}"]
        finally:    # finally 块：无论验证成功还是失败，finally 中的代码一定会执行。
            # Clean up
            if os.path.exists(script_path):
                try:
                    logger.debug(f"Removing temporary script: {script_path}")
                    os.unlink(script_path)  # 强制删除临时文件。
                except Exception as e:
                    logger.debug(f"Failed to remove temporary script: {e}")

    def check_code_safety(self, code: str) -> List[str]:
        """
        Flag high-risk Octave commands before execution.

        The agent is intended for simulations, so filesystem and shell commands
        are blocked by default to keep generated scripts safe and reproducible.
        """
        issues = []
        for pattern in self.DANGEROUS_PATTERNS:
            # 正则按多行扫一遍，尽量在执行前就拦住危险命令。
            if re.search(pattern, code, flags=re.IGNORECASE | re.MULTILINE):
                issues.append(f"Blocked potentially unsafe command pattern: {pattern}")
        return issues

    @staticmethod
    def _write_run_metadata(
        metadata_path: pathlib.Path,
        metadata: Dict[str, Union[str, bool, float, None]],
    ) -> None:
        # 每次运行都留一份 metadata，后续复现实验或排错更方便。
        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def execute_code(
            self,
            code: str,
            progress_callback: Optional[Callable[[int], None]] = None,
            timeout_seconds: Optional[float] = None,
    ) -> Tuple[str, Dict[str, Union[str, bool, float, None]]]:
        # progress_callback是可选的参数在 execute_code 内部，
        # 代码会在不同阶段（如“开始准备”、“正在运行”、“完成”）调用这个函数。
        # 它会传回一个 0 到 100 的整数，代表当前的进度百分比。
        """
        Execute Octave code and capture the results.

        Args:
            code: Octave code to execute.
            progress_callback: Optional callback function for progress updates
            timeout_seconds: Mark the run as failed if completed runtime exceeds
                this threshold. Long-running evals should still use the
                evaluation runner's process-level timeout.

        Returns:
            A tuple containing:
                - A message describing the execution result
                - A dictionary with detailed execution results
        """
        if progress_callback:
            progress_callback(5)

        # 前期检查和准备
        if not self.is_available:
            logger.warning("Octave Engine not available for execution")
            if progress_callback:
                progress_callback(100)
            return "Octave Engine not available.", {
                "success": False,
                "error": "Octave Engine not available."
            }

        if not code:
            logger.warning("No code provided for execution")
            if progress_callback:
                progress_callback(100)
            return "No code to execute.", {
                "success": False,
                "error": "No code provided."
            }

        safety_issues = self.check_code_safety(code)
        if safety_issues:
            # 安全检查失败时直接返回，不再把代码交给 Octave。
            logger.warning(f"Blocked unsafe Octave code: {safety_issues[0]}")
            if progress_callback:
                progress_callback(100)
            message = "Code blocked by safety check:\n" + "\n".join(safety_issues)
            return message, {
                "success": False,
                "error": message,
                "blocked_safety": True,
                "safety_issues": "\n".join(safety_issues),
            }

        # Skip ASCII cleaning - Octave handles UTF-8 well
        logger.debug("Preparing code for execution")
        cleaned_code = code
        if progress_callback:
            progress_callback(10)

        # 生成唯一标识符
        unique_id = hashlib.md5(
            (code + str(time.time())).encode()).hexdigest()[:8]
        script_name = f"sim_script_{unique_id}"
        
        # 构建目录结构
        current_dir = os.getcwd()
        project_root = pathlib.Path(__file__).parent.parent
        # 输出保存到output
        output_base_dir = project_root / "output"
        os.makedirs(output_base_dir, exist_ok=True)
        
        # 创建本次运行的专属文件夹
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        results_dir_name = f"run_{timestamp}_{unique_id}"
        results_dir = output_base_dir / results_dir_name
        os.makedirs(results_dir, exist_ok=True)
        script_path = results_dir / f"{script_name}.m"
        metadata_path = results_dir / "run_metadata.json"
        code_hash = hashlib.sha256(cleaned_code.encode("utf-8")).hexdigest()

        # Paths for Octave (forward slashes)
        # Windows 系统使用反斜杠 \ 作为路径分隔符，而 Octave通常只识别正斜杠 /。
        results_dir_octave = str(results_dir).replace(os.sep, '/')
        script_path_octave = str(script_path).replace(os.sep, '/')
        output_path_octave = os.path.join(str(results_dir), 'output.txt').replace(os.sep, '/')
        
        # 规划绘图存储路径
        output_figures_dir = project_root / "output" / "figures"
        os.makedirs(output_figures_dir, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        figure_filename = f"figure_{timestamp}_{unique_id}.png"
        figure_path = output_figures_dir / figure_filename
        figure_path_octave = str(figure_path).replace(os.sep, '/')

        logger.debug(f"Created execution directory: {results_dir}")
        logger.debug(f"Created script file: {script_path}")

        if progress_callback:
            progress_callback(15)

        try:
            # 在之前创建好的隔离目录script_path中，生成一个 .m 文件
            with open(script_path, 'w', encoding='utf-8') as script_file:
                script_file.write(cleaned_code)

            logger.debug("Preparing Octave execution commands")


            if progress_callback:
                progress_callback(20)

            logger.debug("Executing Octave script")

            error_msg = ""
            execution_runtime = 0.0
            success = True
            started_at = time.strftime("%Y-%m-%dT%H:%M:%S")

            # If no exception was raised in Python, check if Octave set an error message internally
            # (This requires a slightly different Octave script structure to return the variable)
            # Simplified approach: If Python didn't throw, assume success unless we implement a return var fetch.
            # Let's refine the Octave script to NOT rethrow, so we can fetch 'error_msg'.

            # Refined Execution Strategy:
            # 1. Run code in a way that captures error string to a variable we can fetch.
            # 2. Show figures in GUI windows (not just save to file)

            # Re-defining the command to ensure we can fetch 'error_msg' variable
            timeout_limit = float(timeout_seconds) if timeout_seconds else 0.0
            safe_commands = f"""
            cd('{results_dir_octave}');
            addpath('{results_dir_octave}');
            try
                graphics_toolkit('gnuplot');
            catch
            end
            try
                set(0, 'defaultfigurevisible', 'off');
                close all;
            catch
            end
            diary('{output_path_octave}');
            error_msg = '';
            execution_seconds = 0;
            start_time = tic();
            try
                {script_name};
                figs = findall(0, 'Type', 'Figure');
                if ~isempty(figs)
                    % Pause to let GUI render and window appear
                    pause(0.5);
                    % Save figure to file (after window is shown)
                    try
                        graphics_toolkit('gnuplot');
                        set(gcf, 'visible', 'off');
                    catch
                    end
                    print(gcf, '-dpng', '{figure_path_octave}');
                end
            catch ME
                error_msg = ME.message;
            end
            execution_seconds = toc(start_time);
            if isempty(error_msg) && {timeout_limit} > 0 && execution_seconds > {timeout_limit}
                error_msg = sprintf('Execution exceeded timeout %.2f seconds (elapsed %.2f seconds).', {timeout_limit}, execution_seconds);
            end
            diary off;
            rmpath('{results_dir_octave}');
            """

            try:
                self.eng.eval(safe_commands)    # 发送指令
                # 如果 Octave 进程直接挂了（比如内存溢出），这里会抛出 Python 异常，被 except 捕获。
                try:
                    # 正常情况下从 Octave 工作区拉回错误变量，比解析 stdout 稳。
                    fetched_msg = self.eng.pull("error_msg")
                except Exception:
                    fetched_msg = self.eng.eval("error_msg")
                if fetched_msg and len(fetched_msg) > 0:
                    # 如果 Octave 没挂，Python 会主动问 Octave：“嘿，你的 error_msg 变量里有东西吗？”
                    success = False  # 业务逻辑失败
                    error_msg = fetched_msg
                try:
                    # runtime 也从 Octave 侧拿，和实际脚本执行时间更接近。
                    fetched_seconds = self.eng.pull("execution_seconds")
                    execution_runtime = float(fetched_seconds)
                except Exception:
                    execution_runtime = 0.0
            except Exception as e:
                success = False # 系统级崩溃
                error_msg = str(e)

            if progress_callback:
                progress_callback(70)

            # Check for output and figure
            output_path_py = os.path.join(results_dir, "output.txt")
            
            # Use the actual figure path (output/figures/), not the temp directory
            # figure_path was already defined earlier as the path to output/figures/
            figure_path_py = str(figure_path) if 'figure_path' in locals() else os.path.join(str(results_dir), "figure.png")

            if progress_callback:
                progress_callback(80)

            # Read and clean output file if it exists
            cleaned_output = None
            if os.path.exists(output_path_py):
                try:
                    with open(output_path_py, 'r', encoding='utf-8') as f:
                        output_content = f.read()
                    # Clean Octave output by removing prompts and unwanted lines
                    # diary 文件里可能带交互提示符，这里只保留用户真正输出。
                    lines = output_content.split('\n')
                    cleaned_lines = []
                    for line in lines:
                        # Remove Octave prompts (e.g., octave:1>)
                        line = line.strip()
                        if line and not line.startswith('octave:'):
                            cleaned_lines.append(line)
                    cleaned_output = '\n'.join(cleaned_lines)
                    # Write cleaned output back to file
                    with open(output_path_py, 'w', encoding='utf-8') as f:
                        f.write(cleaned_output)
                except Exception as e:
                    logger.debug(f"Error cleaning output file: {e}")

            # Prepare result
            result = {
                "script_executed": script_name, # 记录刚才运行的是哪个脚本（用于日志追踪）。
                "success": success, # 布尔值，告诉调用者是成功还是失败。
                "script_path": str(script_path),
                "results_dir": str(results_dir),
                "metadata": str(metadata_path),
                "code_hash": code_hash,
                "runtime_seconds": round(execution_runtime, 3),
                "timeout_seconds": timeout_seconds,
                "timed_out": bool(timeout_seconds and not success and "timeout" in str(error_msg).lower()),
                "output": output_path_py if os.path.exists(output_path_py) else None,
                # 智能返回。只有当 output.txt 真的在硬盘上存在时，才返回路径；
                # 否则返回 None。这避免了调用者拿到一个打不开的文件路径。
                "figure": figure_path_py if os.path.exists(figure_path_py) else None,
                # 智能返回。同上，只有图片真的生成了，才返回图片路径。
                "error": error_msg if error_msg else None,
                "cleaned_output": cleaned_output
            }

            metadata = {
                # metadata 和 result 字段基本对齐，方便程序读也方便人看。
                "script_name": script_name,
                "script_path": str(script_path),
                "results_dir": str(results_dir),
                "output_path": result["output"],
                "figure_path": result["figure"],
                "success": success,
                "error": error_msg if error_msg else None,
                "runtime_seconds": round(execution_runtime, 3),
                "timeout_seconds": timeout_seconds,
                "timed_out": result["timed_out"],
                "code_hash": code_hash,
                "started_at": started_at,
                "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            self._write_run_metadata(metadata_path, metadata)

            if success:
                if cleaned_output:
                    message = f"Simulation executed successfully.\n\nOutput:\n{cleaned_output}"
                else:
                    message = "Simulation executed successfully."
            else:
                message = f"Simulation failed: {error_msg}"

            if progress_callback:
                progress_callback(100)

            return message, result

        except Exception as e:
            if progress_callback:
                progress_callback(100)
            message = f"Error: {str(e)}"
            return message, {
                "script_executed": script_name,
                "success": False,
                "error": str(e)
            }
        finally:
            # Keep the generated script with the run artifacts so experiments can
            # be inspected and reproduced during thesis defense.
            logger.debug(f"Preserving script file for reproducibility: {script_path}")

    def shutdown(self) -> None:
        """Shutdown the Octave Engine."""
        if self.is_available:
            try:
                logger.info("Shutting down GNU Octave Engine")
                # Close the Oct2Py session properly
                if hasattr(self, 'eng') and self.eng is not None:
                    # 先温和退出，不行再尝试杀掉底层进程。
                    try:
                        self.eng.exit()
                    except Exception as exit_err:
                        logger.debug(f"Error during exit(): {exit_err}")
                    # Force close the process
                    try:
                        if hasattr(self.eng, 'proc') and self.eng.proc:
                            self.eng.proc.kill()
                    except Exception as kill_err:
                        logger.debug(f"Error killing process: {kill_err}")
                self.is_available = False
                self.eng = None
                logger.success("GNU Octave Engine shut down successfully")
            except Exception as e:
                logger.error(f"Error shutting down GNU Octave Engine: {e}")
        else:
            logger.debug("Octave Engine not available for shutdown")

    @staticmethod
    def _clean_ascii(text: str) -> str:
        """
        Clean text to ASCII to avoid encoding issues.
        (Kept from original, though Octave handles UTF-8 better, safety first).
        """
        # 把字符串里的非 ASCII 字符（比如中文、特殊符号、表情）全部剔除，只保留纯英文和数字。
        return unicodedata.normalize("NFKD", text).encode(
            "ascii", "ignore").decode("ascii")
