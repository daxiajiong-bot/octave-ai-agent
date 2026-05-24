# Octave AI Agent

[English Version](README.md)

Octave AI Agent 是一个面向 GNU Octave 科学计算与仿真的命令行智能体。它可以根据自然语言生成 Octave 代码，执行仿真，保存结果图像，并在代码出错时尝试自动修复。

## 项目信息

- 作者：人工智能2201班 王贤炯
- 学院：贵州大学计算机科学与技术学院
- 指导教师：汤金川老师
- 项目方向：面向科学计算与仿真任务的大模型智能体应用研究

本项目围绕“自然语言驱动的 GNU Octave 仿真代码生成与执行”展开，探索大语言模型、RAG 案例检索、本地模型部署和自动错误修复在科学计算场景中的应用。项目旨在降低仿真建模与代码调试门槛，为教学实验、课程设计、科研原型验证和本地大模型微调演示提供一个可运行、可扩展的基础框架。

项目支持两类模型：

- 云端 OpenAI 兼容接口，例如 DashScope/Qwen。
- 本地 Ollama 模型，例如 `phi3:mini`、`qwen2.5-coder:0.5b`。

项目还内置了轻量级 RAG 知识库，会在生成代码和修复错误时检索历史案例作为参考。

## 功能特点

- 根据自然语言描述生成 GNU Octave 仿真代码。
- 支持执行生成的 Octave 脚本并保存文本输出和图像。
- 支持 GUI 模式预览图像，用户可以手动关闭图像窗口。
- 支持后台模式执行，适合批量测试和自动评测。
- 支持云端模型和本地 Ollama 模型切换。
- 支持 RAG 案例检索，提高小模型生成稳定性。
- 成功执行的新任务可以沉淀为新的 generation 案例。
- 修复成功的错误可以沉淀为 fix 案例。

## 环境要求

请先准备：

- Python 3.8 或更高版本
- Poetry
- GNU Octave
- 可选：Ollama，用于运行本地大模型

确认 Octave 可以在命令行中运行：

```powershell
octave --version
```

## 安装

克隆项目后进入目录：

```powershell
cd octave-ai-agent
poetry install
```

## 配置模型

复制环境变量示例文件：

```powershell
copy .env.example .env
```

然后编辑 `.env`。本项目支持同时配置云端和本地两个后端，用户可以自己修改 API、base URL 和默认模型。

注意：`.env` 中会保存你的 API Key，请不要把 `.env` 上传到 GitHub。

### 云端模型配置

在 `.env` 中填写云端后端。DashScope/Qwen 示例：

```env
CLOUD_API_KEY=你的云端API_Key
CLOUD_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
CLOUD_DEFAULT_MODEL=qwen3.5-plus
```

如果你使用其他 OpenAI 兼容服务，把 `CLOUD_BASE_URL` 和 `CLOUD_DEFAULT_MODEL` 改成对应服务的值即可。

然后运行：

```powershell
poetry run octave-ai-agent interactive --model qwen3.5-plus
```

### 本地模型配置

先安装 Ollama，并拉取一个模型：

```powershell
ollama pull phi3:mini
```

在 `.env` 中填写：

```env
LOCAL_API_KEY=ollama
LOCAL_BASE_URL=http://localhost:11434/v1
LOCAL_DEFAULT_MODEL=phi3:mini
```

如果你使用 LM Studio、vLLM 或其他本地 OpenAI 兼容服务，请把 `LOCAL_BASE_URL` 改成对应地址。

然后运行：

```powershell
poetry run octave-ai-agent interactive --model phi3:mini
```

在交互菜单中选择云端模型时，程序会读取 `CLOUD_BASE_URL` 和 `CLOUD_API_KEY`；选择本地模型时，程序会读取 `LOCAL_BASE_URL` 和 `LOCAL_API_KEY`。这些值都由 `.env` 控制，不需要修改代码。

## 基本使用

启动交互模式：

```powershell
poetry run octave-ai-agent interactive
```

程序会先让你选择模型，然后输入仿真任务。例如：

```text
仿真一个阻尼质量-弹簧系统，质量为 1 kg，阻尼系数 0.2，弹簧刚度 4，初始位移 1，初始速度 0，时间范围 0 到 20 秒。绘制位移随时间变化曲线，并打印最终位移。
```

生成代码后，菜单会提供：

```text
1. Execute simulation
2. Modify / improve the code
3. Save code to file
4. Start new task
5. Switch model
6. Exit
```

执行仿真时有两种方式：

- `Launch Octave GUI`：打开 Octave 图形窗口，适合人工查看图像。关闭图像窗口后预览结束。
- `Run in background`：后台执行并保存结果，适合自动化测试。

执行已有 `.m` 文件：

```powershell
poetry run octave-ai-agent execute path/to/script.m
```

## RAG 知识库

默认 RAG 知识库文件是：

```text
rag_cases.json
```

RAG 中主要有两类案例：

- `generation`：用于生成代码前检索相似任务。
- `fix`：用于代码报错后检索相似修复案例。

当新任务成功执行后，系统可以把该任务和代码沉淀为新的 `generation` 案例。  
当代码经过修复并成功执行后，系统可以把错误、原始代码和修复后代码沉淀为新的 `fix` 案例。

如果你在做正式评测，可以使用只读 RAG，避免评测过程中污染知识库。

重建默认 RAG 案例库：

```powershell
poetry run python evals/seed_rag_cases.py
```

## 评测

快速检查评测流程是否能跑通：

```powershell
poetry run python evals/run_eval.py --dry-run --limit 3
```

运行小规模评测：

```powershell
poetry run python evals/run_eval.py --models qwen3.5-plus phi3:mini --limit 5
```

评测结果会写入：

```text
output/evals/
```

该目录默认不会上传到 GitHub。

## 测试

运行单元测试：

```powershell
poetry run pytest tests/unit
```

## 常见问题

### 1. 报错：API key not found

请确认已经创建 `.env`，并填写了 `CLOUD_API_KEY`。

如果使用 Ollama，本地模型可以写：

```env
LOCAL_API_KEY=ollama
```

### 2. 本地模型无法连接

请确认 Ollama 正在运行：

```powershell
ollama list
```

并确认 `.env` 中是：

```env
LOCAL_BASE_URL=http://localhost:11434/v1
```

### 3. Octave 无法启动

请确认 GNU Octave 已安装，并且 `octave` 或 `octave-gui` 可以在命令行中找到。

如果 GUI 路径无法自动找到，可以设置环境变量：

```env
OCTAVE_GUI_EXE=你的octave-gui可执行文件路径
```

### 4. 生成代码成功，但执行失败

可以在菜单中选择自动修复。系统会把错误信息交给模型，并尝试重新生成可执行代码。

## 上传 GitHub 前注意

请不要提交以下内容：

- `.env`
- `output/`
- `logs/`
- `.pytest_cache/`
- `__pycache__/`
- `.coverage`
- `coverage.xml`
- 任何 API Key、token、个人路径或运行输出

本项目已经提供 `.gitignore`，默认会忽略这些本地文件。

## 许可证

本项目使用 MIT License。详见 [LICENSE](LICENSE)。

## 致谢

感谢贵州大学计算机科学与技术学院提供的学习与实践环境。感谢汤金川老师在项目选题、技术路线和实验设计方面给予的指导与帮助。
