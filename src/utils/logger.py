"""
Logging utilities for the Octave AI Agent.

This module provides a configurable logging system with colored output
for the Octave AI Agent CLI.
"""

import os
import sys
import logging
from enum import Enum

import colorlog


class LogLevel(Enum):
    """Log levels enum for easier access."""
    DEBUG = logging.DEBUG
    INFO = logging.INFO
    SUCCESS = 25  # 自定义等级
    WARNING = logging.WARNING
    ERROR = logging.ERROR
    CRITICAL = logging.CRITICAL


# 注册该等级的名称
logging.addLevelName(LogLevel.SUCCESS.value, 'SUCCESS')


def success(self, message, *args, **kwargs):
    """Custom success level method for logger."""
    self._log(LogLevel.SUCCESS.value, message, args, **kwargs)


# Add success method to Logger class
logging.Logger.success = success
# 允许开发者调用 logger.success("Task completed!")，通常用于显示绿色的成功提示，比普通的 INFO 更醒目。

class OctaveAILogger:
    """Professional logger for Octave AI Agent with colored output."""

    def __init__(self, name="octave_ai_agent", level=LogLevel.INFO.value):
        """
        Initialize the logger with appropriate handlers and formatters.

        Args:
            name: The name of the logger
            level: The logging level (default: INFO)
        """
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)

        # Clear existing handlers if present 防止在多次导入或调用时出现日志重复打印的问题。
        if self.logger.hasHandlers():
            self.logger.handlers.clear()

        # Create a colored console handler
        console_handler = colorlog.StreamHandler()  # 这是 colorlog 库提供的处理器，专门用于向标准输出（通常是终端/控制台）发送日志
        console_handler.setLevel(level) # 设置该处理器的日志级别。这里的 level 变量通常来自外部传入（CLI 的 --verbose 参数解析后的结果），决定了控制台显示的最低级别（如 INFO 或 DEBUG）

        # Create a colored formatter
        console_formatter = colorlog.ColoredFormatter(
            fmt=(
                '%(log_color)s%(asctime)s [%(levelname)8s] '
                '%(message)s%(reset)s'
            ),
            datefmt='%Y-%m-%d %H:%M:%S',
            log_colors={
                'DEBUG': 'cyan',
                'INFO': 'blue',
                'SUCCESS': 'green',
                'WARNING': 'yellow',
                'ERROR': 'red',
                'CRITICAL': 'bold_red,bg_white',
            },
            secondary_log_colors={},
            style='%'
        )

        console_handler.setFormatter(console_formatter) # 将定义好的“彩色样式”应用到“控制台处理器”上。
        self.logger.addHandler(console_handler) # 最后将这个处理器正式添加到 Logger 实例中，使其生效。

        # Create a file handler if log directory exists or can be created
        log_dir = os.path.join(os.getcwd(), "logs")
        # os.getcwd(): 获取当前工作目录（即用户运行命令时所在的文件夹）
        # os.path.join(..., "logs"):拼接路径，目标是在当前目录下创建一个名为 logs 的文件夹
        if not os.path.exists(log_dir):
            try:
                os.makedirs(log_dir)
                self._add_file_handler(log_dir, name)
            except Exception:
                # Silently continue if log directory can't be created
                pass
        else:
            self._add_file_handler(log_dir, name)

    def _add_file_handler(self, log_dir, name):
        """Add a file handler for persistent logging."""
        # 文件日志固定 DEBUG 级别，终端可以安静一点，排错时文件还留着。
        file_handler = logging.FileHandler(
            os.path.join(log_dir, f"{name}.log")
        )
        file_handler.setLevel(LogLevel.DEBUG.value)
        file_formatter = logging.Formatter(
            '%(asctime)s [%(levelname)8s] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(file_formatter)
        self.logger.addHandler(file_handler)

    def debug(self, message, *args, **kwargs):
        """Log a debug message."""
        self.logger.debug(message, *args, **kwargs)

    def info(self, message, *args, **kwargs):
        """Log an info message."""
        self.logger.info(message, *args, **kwargs)

    def success(self, message, *args, **kwargs):
        """Log a success message."""
        self.logger.success(message, *args, **kwargs)

    def warning(self, message, *args, **kwargs):
        """Log a warning message."""
        self.logger.warning(message, *args, **kwargs)

    def error(self, message, *args, **kwargs):
        """Log an error message."""
        self.logger.error(message, *args, **kwargs)

    def critical(self, message, *args, **kwargs):
        """Log a critical message."""
        self.logger.critical(message, *args, **kwargs)

    def set_level(self, level):
        """Change the logging level dynamically."""
        if isinstance(level, LogLevel):
            # 允许外部直接传 LogLevel，也允许传 logging 的整数级别。
            level = level.value

        self.logger.setLevel(level)
        for handler in self.logger.handlers:
            if isinstance(handler, colorlog.StreamHandler):
                # 只调整控制台 handler，文件日志继续保留完整 DEBUG 记录。
                handler.setLevel(level)


# Create a singleton instance for import
logger = OctaveAILogger()
