---
name: "octave-ai-assistant"
description: "Provides Octave code generation, execution, and optimization capabilities. Invoke when user needs help with GNU Octave programming, code generation, error fixing, or performance optimization."
---

# Octave AI Assistant

This skill leverages the Octave AI Agent to provide intelligent assistance for GNU Octave programming tasks. It can generate code from natural language prompts, validate syntax, fix errors, execute code, optimize performance, and generate documentation.

## Features

### 1. Code Generation
- Generate Octave code from natural language descriptions
- Supports both local models (Ollama) and cloud models (DeepSeek, OpenAI)
- Maintains conversation context for multi-turn interactions

### 2. Code Execution
- Execute generated Octave code
- Validate syntax and automatically fix errors
- Handle execution failures with intelligent retry mechanisms

### 3. Code Optimization
- Optimize existing Octave code for performance and readability
- Provide detailed explanations of optimization changes
- Only available for cloud models with larger context windows

### 4. Documentation Generation
- Generate comprehensive documentation for Octave code
- Include function references, usage examples, and edge cases
- Only available for cloud models

## Usage Examples

### Example 1: Generate and Execute Code
```python
from src.octagent import OctaveAIAgent

# Initialize the agent
agent = OctaveAIAgent(model="phi3:mini")  # Using local model

# Generate code from prompt
result = agent.run("Create a function to calculate the Fibonacci sequence up to n terms")

# Output results
print("Generated code:")
print(result["code"])
print("\nExecution result:")
print(result["result"])
print("\nSuccess:", result["success"])
```

### Example 2: Optimize Code
```python
from src.octagent import OctaveAIAgent

# Initialize with cloud model for optimization
agent = OctaveAIAgent(model="qwen3.5-plus")

# Set existing code
agent.octave_code = """
function result = calculate_sum(n)
    result = 0;
    for i = 1:n
        result = result + i;
    end
end
"""

# Optimize code
optimized = agent.optimize_code()
print("Optimized code:")
print(optimized)
```

### Example 3: Generate Documentation
```python
from src.octagent import OctaveAIAgent

# Initialize with cloud model
agent = OctaveAIAgent(model="qwen3.5-plus")

# Set code to document
agent.octave_code = """
function [x, y] = runge_kutta(f, t0, y0, tf, h)
    % Runge-Kutta 4th order method for ODEs
    t = t0:h:tf;
    n = length(t);
    y = zeros(n, length(y0));
    y(1,:) = y0;
    
    for i = 1:n-1
        k1 = h * f(t(i), y(i,:));
        k2 = h * f(t(i) + h/2, y(i,:) + k1/2);
        k3 = h * f(t(i) + h/2, y(i,:) + k2/2);
        k4 = h * f(t(i) + h, y(i,:) + k3);
        y(i+1,:) = y(i,:) + (k1 + 2*k2 + 2*k3 + k4)/6;
    end
    
    x = t;
end
"""

# Generate documentation
docs = agent.generate_documentation()
print("Documentation:")
print(docs)
```

## Model Selection

### Local Models
- **Advantages**: Offline operation, privacy, lower cost
- **Disadvantages**: Limited context window, fewer capabilities
- **Recommended**: `phi3:mini` (2GB), `llama3.2:3b` (3GB)

### Cloud Models
- **Advantages**: Larger context window, more capabilities, better performance
- **Disadvantages**: Requires API key, internet connection, potential cost
- **Recommended**: `qwen3.5-plus`, `deepseek-coder-v2`, `gpt-4o`

## Error Handling

The agent includes robust error handling:
- Automatic syntax validation
- Intelligent error fixing with multiple retries
- Error learning system to improve future fixes
- Fallback mechanisms for model failures

## Best Practices

1. **Be specific** in your prompts for better code generation
2. **Use cloud models** for complex tasks requiring optimization or documentation
3. **Keep prompts concise** for local models with limited context
4. **Provide examples** when asking for specific functionality
5. **Review generated code** before execution, especially for complex tasks

## Configuration

Set up your `.env` file with the following variables:

```
# For cloud models
OPENAI_API_KEY=your_api_key
OPENAI_MODEL=qwen3.5-plus
OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1

# For local models (no API key required)
# OPENAI_MODEL=phi3:mini
```

This skill provides a powerful interface to the Octave AI Agent, enabling users to leverage AI for Octave programming tasks with both local and cloud model options.
