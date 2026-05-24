"""Deterministic fallback templates for common local-model simulation tasks."""

from __future__ import annotations

import re
from typing import Optional


def _has_all(text: str, *words: str) -> bool:
    haystack = text.lower()
    return all(word.lower() in haystack for word in words)


def _first_number_after(text: str, marker: str, default: float) -> float:
    # 从关键词后面取第一个数字，比如 "mass 2" 里的 2。
    idx = text.lower().find(marker.lower())
    if idx < 0:
        return default
    match = re.search(r"[-+]?\d*\.?\d+(?:e[-+]?\d+)?", text[idx:], re.IGNORECASE)
    return float(match.group(0)) if match else default


def _symbol_value(text: str, symbol: str, default: float) -> float:
    # 支持 R=1000、R is 1000、R:1000 这几种常见写法。
    match = re.search(
        rf"\b{re.escape(symbol)}\b\s*(?:=|is|of|:)?\s*([-+]?\d*\.?\d+(?:e[-+]?\d+)?)",
        text,
        re.IGNORECASE,
    )
    return float(match.group(1)) if match else default


def _time_end(text: str, default: float) -> float:
    # 只抓结束时间，默认起点统一按 0 处理。
    match = re.search(
        r"(?:over|from)\s+[-+]?\d*\.?\d+\s+(?:to|and)\s+([-+]?\d*\.?\d+(?:e[-+]?\d+)?)",
        text,
        re.IGNORECASE,
    )
    return float(match.group(1)) if match else default


def build_local_template(prompt: str) -> Optional[str]:
    """Return a safe Octave template for common simple tasks, or None."""
    text = prompt.lower()

    if _has_all(text, "mass", "spring", "damping"):
        # 常见阻尼弹簧题，直接给 ode45 模板，比小模型临场生成更稳。
        mass = _first_number_after(prompt, "mass", 1.0)
        damping = _first_number_after(prompt, "damping", 0.2)
        stiffness = _first_number_after(
            prompt,
            "spring constant" if "spring constant" in text else "stiffness",
            1.0,
        )
        x0 = _first_number_after(prompt, "initial displacement", 1.0)
        v0 = _first_number_after(prompt, "velocity", 0.0)
        t_end = _time_end(prompt, 20.0)
        return f"""m = {mass:.12g};
c = {damping:.12g};
k = {stiffness:.12g};
y0 = [{x0:.12g}; {v0:.12g}];
tspan = [0 {t_end:.12g}];
f = @(t, y) [y(2); -(c/m)*y(2) - (k/m)*y(1)];
[t, y] = ode45(f, tspan, y0);
figure;
plot(t, y(:,1), 'b-', 'LineWidth', 1.5);
grid on;
xlabel('Time (s)');
ylabel('Displacement (m)');
title('Damped Mass-Spring System');
print(gcf, '-dpng', 'out.png');
fprintf('Final displacement: %.6f\\n', y(end,1));
"""

    if _has_all(text, "rc circuit"):
        # RC 电路阶跃响应，参数没写清楚就用一组温和默认值。
        resistance = _symbol_value(prompt, "R", 1000.0)
        capacitance = _symbol_value(prompt, "C", 1e-6)
        voltage = _first_number_after(prompt, "input voltage", 5.0)
        v0 = _first_number_after(prompt, "initial capacitor voltage", 0.0)
        t_end = _time_end(prompt, 0.01)
        return f"""R = {resistance:.12g};
C = {capacitance:.12g};
Vin = {voltage:.12g};
v0 = {v0:.12g};
tspan = [0 {t_end:.12g}];
f = @(t, v) (Vin - v) / (R*C);
[t, v] = ode45(f, tspan, v0);
figure;
plot(t, v, 'b-', 'LineWidth', 1.5);
grid on;
xlabel('Time (s)');
ylabel('Capacitor voltage (V)');
title('RC Circuit Step Response');
print(gcf, '-dpng', 'out.png');
fprintf('Final capacitor voltage: %.6f\\n', v(end));
"""

    if _has_all(text, "pendulum", "small-angle"):
        # 小角度单摆用线性化方程，避免引入复杂非线性。
        length = _first_number_after(prompt, "length", 1.0)
        gravity = _first_number_after(prompt, "gravity", 9.81)
        theta0 = _first_number_after(prompt, "initial angle", 0.2)
        if re.search(r"\b(?:zero|0)\s+angular velocity\b", prompt, re.IGNORECASE):
            omega0 = 0.0
        else:
            omega0 = _first_number_after(prompt, "angular velocity", 0.0)
        t_end = _time_end(prompt, 10.0)
        return f"""L = {length:.12g};
g = {gravity:.12g};
theta0 = {theta0:.12g};
omega0 = {omega0:.12g};
y0 = [theta0; omega0];
tspan = [0 {t_end:.12g}];
f = @(t, y) [y(2); -(g/L)*y(1)];
[t, y] = ode45(f, tspan, y0);
theta = y(:,1);
figure;
plot(t, theta, 'b-', 'LineWidth', 1.5);
grid on;
xlabel('Time (s)');
ylabel('Angle (rad)');
title('Small-Angle Pendulum');
print(gcf, '-dpng', 'out.png');
period = 2*pi*sqrt(L/g);
fprintf('Estimated period: %.6f\\n', period);
"""

    if _has_all(text, "monte carlo", "pi"):
        # Monte Carlo 估计 pi 不依赖 Octave 额外包，适合本地模板兜底。
        samples = int(_first_number_after(prompt, "with", 20000.0))
        return f"""n = {samples};
x = rand(n, 1);
y = rand(n, 1);
inside = (x.^2 + y.^2) <= 1;
pi_est = 4 * sum(inside) / n;
figure;
plot(x(inside), y(inside), 'b.', x(~inside), y(~inside), 'r.');
axis equal;
grid on;
xlabel('x');
ylabel('y');
title('Monte Carlo Pi Estimate');
print(gcf, '-dpng', 'out.png');
fprintf('Estimated pi: %.6f\\n', pi_est);
"""

    if _has_all(text, "least squares"):
        # 最小二乘模板固定生成一组带噪声数据，方便直接画拟合线。
        return """x = linspace(0, 10, 80)';
y_true = 2.5*x - 1.0;
y = y_true + 0.5*randn(size(x));
A = [x ones(size(x))];
coef = A \\ y;
y_fit = A * coef;
figure;
plot(x, y, 'b.', x, y_fit, 'r-', 'LineWidth', 1.5);
grid on;
xlabel('x');
ylabel('y');
title('Linear Least Squares Fit');
print(gcf, '-dpng', 'out.png');
fprintf('Slope: %.6f\\n', coef(1));
fprintf('Intercept: %.6f\\n', coef(2));
"""

    if _has_all(text, "random walk", "2d"):
        # 二维随机游走只用基础矩阵操作，不需要统计工具箱。
        steps = int(_first_number_after(prompt, "with", 1000.0))
        return f"""n = {steps};
r = randi(4, n, 1);
dx = zeros(n, 1);
dy = zeros(n, 1);
dx(r == 1) = 1;
dx(r == 2) = -1;
dy(r == 3) = 1;
dy(r == 4) = -1;
x = [0; cumsum(dx)];
y = [0; cumsum(dy)];
figure;
plot(x, y, 'b-', 'LineWidth', 1.2);
axis equal;
grid on;
xlabel('x');
ylabel('y');
title('2D Random Walk');
print(gcf, '-dpng', 'out.png');
dist_final = sqrt(x(end)^2 + y(end)^2);
fprintf('Final distance from origin: %.6f\\n', dist_final);
"""

    return None
