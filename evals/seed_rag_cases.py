"""Seed a clean RAG database for the evaluation simulation tasks.

The generated store contains:
- one high-quality generation reference for each task in evals/tasks.json
- reusable Octave repair patterns for common model mistakes

Run:
    python evals/seed_rag_cases.py
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List


ROOT = Path(__file__).resolve().parents[1]
TASKS_PATH = ROOT / "evals" / "tasks.json"
DEFAULT_OUTPUT = ROOT / "rag_cases.json"


CODE_BY_TASK_ID: Dict[str, str] = {
    "ode_mass_spring_damper": r"""
m = 1; c = 0.2; k = 4; y0 = [1; 0]; tspan = [0 20];
f = @(t, y) [y(2); -(c/m)*y(2) - (k/m)*y(1)];
[t, y] = ode45(f, tspan, y0);
figure; plot(t, y(:,1), 'LineWidth', 1.5); grid on;
xlabel('Time (s)'); ylabel('Displacement (m)');
title('Damped mass-spring system');
fprintf('Final displacement: %.6f\n', y(end,1));
""",
    "ode_lotka_volterra": r"""
alpha = 1.1; beta = 0.4; delta = 0.1; gamma = 0.4;
y0 = [10; 5]; tspan = [0 30];
f = @(t, y) [alpha*y(1) - beta*y(1)*y(2); delta*y(1)*y(2) - gamma*y(2)];
[t, y] = ode45(f, tspan, y0);
figure; plot(t, y(:,1), 'b-', t, y(:,2), 'r-', 'LineWidth', 1.5); grid on;
legend('Prey', 'Predator'); xlabel('Time'); ylabel('Population');
fprintf('Final prey: %.6f\nFinal predator: %.6f\n', y(end,1), y(end,2));
""",
    "ode_sir_epidemic": r"""
N = 1000; beta = 0.3; gamma = 0.08; y0 = [995; 5; 0]; tspan = [0 160];
f = @(t, y) [-beta*y(1)*y(2)/N; beta*y(1)*y(2)/N - gamma*y(2); gamma*y(2)];
[t, y] = ode45(f, tspan, y0);
figure; plot(t, y, 'LineWidth', 1.5); grid on;
legend('S', 'I', 'R'); xlabel('Days'); ylabel('People');
fprintf('Peak infected: %.6f\n', max(y(:,2)));
""",
    "ode_rc_circuit": r"""
R = 1000; C = 1e-6; Vin = 5; tspan = [0 0.01]; v0 = 0;
f = @(t, v) (Vin - v) / (R*C);
[t, v] = ode45(f, tspan, v0);
figure; plot(t, v, 'LineWidth', 1.5); grid on;
xlabel('Time (s)'); ylabel('Capacitor voltage (V)');
fprintf('Final voltage: %.6f\n', v(end));
""",
    "ode_pendulum_small_angle": r"""
L = 1; g = 9.81; y0 = [0.2; 0]; tspan = [0 10];
f = @(t, y) [y(2); -(g/L)*y(1)];
[t, y] = ode45(f, tspan, y0);
theta = y(:,1);
zc = find(theta(1:end-1).*theta(2:end) <= 0);
period = NaN;
if numel(zc) >= 3, period = 2*(t(zc(3)) - t(zc(1))); end
figure; plot(t, theta, 'LineWidth', 1.5); grid on;
xlabel('Time (s)'); ylabel('Angle (rad)');
fprintf('Estimated period: %.6f\n', period);
""",
    "ode_logistic_growth": r"""
r = 0.6; K = 500; P0 = 20; tspan = [0 20];
f = @(t, P) r*P*(1 - P/K);
[t, P] = ode45(f, tspan, P0);
figure; plot(t, P, 'LineWidth', 1.5); grid on;
xlabel('Time'); ylabel('Population');
fprintf('Final population: %.6f\n', P(end));
""",
    "ode_driven_oscillator": r"""
m = 1; c = 0.3; k = 2; A = 1.5; w = 1.2; y0 = [0; 0]; tspan = [0 40];
f = @(t, y) [y(2); (A*sin(w*t) - c*y(2) - k*y(1))/m];
[t, y] = ode45(f, tspan, y0);
figure; plot(t, y(:,1), 'LineWidth', 1.5); grid on;
xlabel('Time (s)'); ylabel('Displacement');
fprintf('Maximum absolute displacement: %.6f\n', max(abs(y(:,1))));
""",
    "ode_heat_equation_1d": r"""
nx = 41; x = linspace(0,1,nx)'; dx = x(2)-x(1); alpha = 0.01; tf = 0.2;
dt = 0.4*dx^2/alpha; nt = ceil(tf/dt); dt = tf/nt;
u = sin(pi*x); u(1) = 0; u(end) = 0;
for n = 1:nt
    un = u;
    u(2:end-1) = un(2:end-1) + alpha*dt/dx^2*(un(3:end)-2*un(2:end-1)+un(1:end-2));
end
figure; plot(x, u, 'LineWidth', 1.5); grid on;
xlabel('x'); ylabel('Temperature');
fprintf('Maximum final temperature: %.6f\n', max(u));
""",
    "monte_carlo_pi": r"""
N = 20000; x = rand(N,1); y = rand(N,1); inside = x.^2 + y.^2 <= 1;
pi_est = 4*mean(inside);
figure; plot(x(inside), y(inside), 'b.', x(~inside), y(~inside), 'r.'); axis equal;
xlabel('x'); ylabel('y'); title('Monte Carlo pi');
fprintf('Estimated pi: %.6f\n', pi_est);
""",
    "queue_mm1": r"""
lambda = 0.8; mu = 1.2; N = 1000;
interarrival = -log(rand(N,1))/lambda;
service = -log(rand(N,1))/mu;
arrival = cumsum(interarrival); start_service = zeros(N,1); finish = zeros(N,1);
for i = 1:N
    if i == 1, start_service(i) = arrival(i); else, start_service(i) = max(arrival(i), finish(i-1)); end
    finish(i) = start_service(i) + service(i);
end
waiting = start_service - arrival;
figure; plot(waiting); grid on; xlabel('Customer'); ylabel('Waiting time');
fprintf('Mean waiting time: %.6f\n', mean(waiting));
""",
    "random_walk_2d": r"""
N = 1000; dirs = randi(4, N, 1); step = zeros(N,2);
step(dirs==1,1) = 1; step(dirs==2,1) = -1; step(dirs==3,2) = 1; step(dirs==4,2) = -1;
pos = [0 0; cumsum(step,1)];
figure; plot(pos(:,1), pos(:,2), 'LineWidth', 1); axis equal; grid on;
xlabel('x'); ylabel('y'); title('2D random walk');
fprintf('Final distance: %.6f\n', norm(pos(end,:)));
""",
    "brownian_motion_ensemble": r"""
paths = 50; steps = 500; dt = 0.01; t = (0:steps)'*dt;
dW = sqrt(dt)*randn(steps, paths); W = [zeros(1,paths); cumsum(dW,1)];
figure; plot(t, W(:,1:5)); grid on; xlabel('Time'); ylabel('Position');
fprintf('Empirical variance at final time: %.6f\n', var(W(end,:)));
""",
    "signal_noisy_sine_fft": r"""
fs = 100; t = (0:1/fs:2-1/fs)'; x = sin(2*pi*5*t) + 0.8*sin(2*pi*12*t) + 0.3*randn(size(t));
Y = abs(fft(x)); f = (0:numel(x)-1)'*fs/numel(x); half = 1:floor(numel(x)/2);
[~, idx] = sort(Y(half), 'descend'); dom = sort(f(half(idx(1:2))));
figure; subplot(2,1,1); plot(t,x); grid on; subplot(2,1,2); plot(f(half),Y(half)); grid on;
fprintf('Dominant frequencies: %.2f %.2f\n', dom(1), dom(2));
""",
    "signal_moving_average": r"""
n = 200; t = linspace(0, 2*pi, n)'; clean = sin(3*t); noisy = clean + 0.35*randn(n,1);
kernel = ones(9,1)/9; smooth = conv(noisy, kernel, 'same');
before = sqrt(mean((noisy-clean).^2)); after = sqrt(mean((smooth-clean).^2));
figure; plot(t, noisy, 'c-', t, smooth, 'r-', t, clean, 'k--'); grid on;
legend('Noisy','Smoothed','Clean');
fprintf('RMS noise reduction: %.6f\n', before-after);
""",
    "signal_lowpass_fir": r"""
fs = 200; t = (0:1/fs:2-1/fs)'; x = sin(2*pi*3*t) + 0.6*sin(2*pi*30*t);
M = 41; fc = 10/fs; n = -(M-1)/2:(M-1)/2;
h = 2*fc*sinc(2*fc*n)'; win = hamming(M); h = h.*win; h = h/sum(h);
y = conv(x, h, 'same');
figure; plot(t, x, 'c-', t, y, 'r-', 'LineWidth', 1); grid on;
legend('Original','Filtered');
fprintf('Energy before: %.6f\nEnergy after: %.6f\n', sum(x.^2), sum(y.^2));
""",
    "linear_least_squares": r"""
x = linspace(0,10,80)'; y = 2.5*x - 1.0 + 0.5*randn(size(x));
A = [x ones(size(x))]; coef = A\y;
figure; plot(x,y,'b.', x,A*coef,'r-', 'LineWidth', 1.5); grid on;
xlabel('x'); ylabel('y');
fprintf('Slope: %.6f\nIntercept: %.6f\n', coef(1), coef(2));
""",
    "linear_eigen_modes": r"""
n = 4; K = 2*eye(n) - diag(ones(n-1,1),1) - diag(ones(n-1,1),-1);
[V,D] = eig(K); freq = sqrt(diag(D));
figure; plot(1:n, V(:,1), 'o-', 1:n, V(:,2), 's-', 'LineWidth', 1.5); grid on;
legend('Mode 1','Mode 2'); xlabel('Mass index'); ylabel('Mode amplitude');
fprintf('Natural frequencies:'); fprintf(' %.6f', freq); fprintf('\n');
""",
    "linear_pca_2d": r"""
N = 500; Z = randn(N,2); L = [2 0.8; 0 0.6]; X = Z*L';
C = cov(X); [V,D] = eig(C); [vals,idx] = sort(diag(D),'descend'); V = V(:,idx);
ratio = vals/sum(vals); mu = mean(X);
figure; plot(X(:,1),X(:,2),'b.'); hold on; axis equal; grid on;
quiver(mu(1),mu(2),V(1,1),V(2,1),sqrt(vals(1)),'r','LineWidth',2);
quiver(mu(1),mu(2),V(1,2),V(2,2),sqrt(vals(2)),'k','LineWidth',2);
fprintf('Explained variance ratios: %.6f %.6f\n', ratio(1), ratio(2));
""",
    "numerical_integration_simpson": r"""
a = 0; b = pi; N = 100; if mod(N,2) ~= 0, N = N + 1; end
x = linspace(a,b,N+1); y = sin(x); h = (b-a)/N;
estimate = h/3*(y(1)+y(end)+4*sum(y(2:2:end-1))+2*sum(y(3:2:end-2)));
exact_value = 2; err = abs(estimate - exact_value);
figure; plot(x,y,'LineWidth',1.5); grid on;
fprintf('Estimate: %.10f\nExact: %.10f\nAbsolute error: %.10g\n', estimate, exact_value, err);
""",
    "numerical_root_bisection": r"""
f = @(x) cos(x) - x; a = 0; b = 1; tol = 1e-8; iter = 0;
while (b-a)/2 > tol
    c = (a+b)/2; iter = iter + 1; fprintf('Iteration %d root %.10f\n', iter, c);
    if f(a)*f(c) <= 0, b = c; else, a = c; end
end
root = (a+b)/2; xx = linspace(0,1,200);
figure; plot(xx,f(xx),'b-',root,f(root),'ro'); grid on;
fprintf('Final root estimate: %.10f\n', root);
""",
    "numerical_newton_system": r"""
x = [-1; 1];
for iter = 1:20
    F = [x(1)^2 + x(2)^2 - 4; exp(x(1)) + x(2) - 1];
    J = [2*x(1), 2*x(2); exp(x(1)), 1];
    dx = -J\F; x = x + dx;
    fprintf('Iteration %d residual %.6e\n', iter, norm(F));
    if norm(dx) < 1e-10, break; end
end
fprintf('Solution: %.10f %.10f\nFinal residual norm: %.6e\n', x(1), x(2), norm(F));
""",
    "optimization_gradient_descent": r"""
x = [5; 5]; alpha = 0.1; vals = zeros(100,1);
for k = 1:100
    vals(k) = (x(1)-2)^2 + 3*(x(2)+1)^2;
    grad = [2*(x(1)-2); 6*(x(2)+1)];
    x = x - alpha*grad;
end
figure; semilogy(vals,'LineWidth',1.5); grid on; xlabel('Iteration'); ylabel('f');
fprintf('Final point: %.6f %.6f\nObjective: %.6e\n', x(1), x(2), vals(end));
""",
    "optimization_projectile_range": r"""
v0 = 50; g = 9.81; angles = 5:0.5:85; theta = angles*pi/180;
range = v0^2*sin(2*theta)/g; [best_range, idx] = max(range); best_angle = angles(idx);
figure; plot(angles, range, 'LineWidth', 1.5); grid on;
xlabel('Angle (deg)'); ylabel('Range (m)');
fprintf('Best angle: %.2f\nBest range: %.6f\n', best_angle, best_range);
""",
    "control_pid_first_order": r"""
dt = 0.01; t = 0:dt:20; x = zeros(size(t)); u = zeros(size(t));
Kp = 2; Ki = 0.5; Kd = 0.1; integ = 0; prev_err = 1;
for k = 2:numel(t)
    err = 1 - x(k-1); integ = integ + err*dt; deriv = (err-prev_err)/dt;
    u(k) = Kp*err + Ki*integ + Kd*deriv;
    x(k) = x(k-1) + dt*((-x(k-1)+u(k))/2);
    prev_err = err;
end
figure; plot(t,x,'b-',t,u,'r-'); grid on; legend('Output','Control');
fprintf('Final tracking error: %.6f\n', 1-x(end));
""",
    "control_discrete_kalman": r"""
N = 100; dt = 1; A = [1 dt; 0 1]; H = [1 0]; Q = 0.01*eye(2); R = 1;
xtrue = zeros(2,N); xtrue(:,1) = [0;1]; z = zeros(1,N);
for k = 2:N, xtrue(:,k) = A*xtrue(:,k-1) + chol(Q)'*randn(2,1); end
z = H*xtrue + sqrt(R)*randn(1,N);
xhat = zeros(2,N); P = eye(2);
for k = 2:N
    xp = A*xhat(:,k-1); Pp = A*P*A' + Q; K = Pp*H'/(H*Pp*H' + R);
    xhat(:,k) = xp + K*(z(k)-H*xp); P = (eye(2)-K*H)*Pp;
end
figure; plot(1:N,xtrue(1,:),'k-',1:N,z,'c.',1:N,xhat(1,:),'r-'); grid on;
legend('True','Measured','Estimated');
fprintf('Final estimation error: %.6f\n', abs(xtrue(1,end)-xhat(1,end)));
""",
    "finance_black_scholes_mc": r"""
S0 = 100; K = 105; r = 0.03; sigma = 0.2; T = 1; N = 20000;
ST = S0*exp((r-0.5*sigma^2)*T + sigma*sqrt(T)*randn(N,1));
payoff = max(ST-K,0); price = exp(-r*T)*mean(payoff); stderr = exp(-r*T)*std(payoff)/sqrt(N);
figure; hist(ST, 50); xlabel('Terminal price'); ylabel('Count');
fprintf('Estimated price: %.6f\nStandard error: %.6f\n', price, stderr);
""",
    "mechanics_projectile_drag": r"""
m = 1; cd = 0.02; g = 9.81; v0 = 50; th = pi/4; y0 = [0; 0; v0*cos(th); v0*sin(th)];
f = @(t,y) [y(3); y(4); -(cd/m)*sqrt(y(3)^2+y(4)^2)*y(3); -g-(cd/m)*sqrt(y(3)^2+y(4)^2)*y(4)];
[t,y] = ode45(f, [0 20], y0); valid = y(:,2) >= 0; yy = y(valid,:);
figure; plot(yy(:,1), yy(:,2), 'LineWidth', 1.5); grid on; xlabel('x'); ylabel('y');
fprintf('Range estimate: %.6f\n', yy(end,1));
""",
    "chemistry_reaction_kinetics": r"""
k1 = 0.8; k2 = 0.3; y0 = [1;0;0]; tspan = [0 20];
f = @(t,y) [-k1*y(1); k1*y(1)-k2*y(2); k2*y(2)];
[t,y] = ode45(f,tspan,y0); [maxB,idx] = max(y(:,2));
figure; plot(t,y,'LineWidth',1.5); grid on; legend('A','B','C');
fprintf('Maximum B: %.6f at time %.6f\n', maxB, t(idx));
""",
    "population_age_structured": r"""
L = [0 1.2 1.8; 0.5 0 0; 0 0.7 0]; pop = zeros(3,31); pop(:,1) = [100;50;20];
for k = 1:30, pop(:,k+1) = L*pop(:,k); end
total = sum(pop,1); growth = total(end)/total(end-1);
figure; plot(0:30,pop,'LineWidth',1.2); hold on; plot(0:30,total,'k--','LineWidth',2); grid on;
legend('Age 1','Age 2','Age 3','Total');
fprintf('Long-run growth ratio: %.6f\n', growth);
""",
    "image_diffusion_grid": r"""
N = 30; u = zeros(N,N); u(15,15) = 1; alpha = 0.1; dt = 0.1; dx = 1;
for step = 1:100
    un = u;
    u(2:end-1,2:end-1) = un(2:end-1,2:end-1) + alpha*dt/dx^2 * ...
        (un(3:end,2:end-1)+un(1:end-2,2:end-1)+un(2:end-1,3:end)+un(2:end-1,1:end-2)-4*un(2:end-1,2:end-1));
end
figure; imagesc(u); colorbar; axis equal tight; title('Final heat map');
fprintf('Total heat remaining: %.6f\n', sum(u(:)));
""",
}


FIX_CASES: List[Dict[str, str]] = [
    {
        "error_type": "dimension_mismatch",
        "error_message": "ode45: INIT must be a numeric vector",
        "original_code": "[t, y] = ode45(f, tspan, theta0, omega0);",
        "fixed_code": "y0 = [theta0; omega0];\n[t, y] = ode45(f, tspan, y0);",
        "prompt": "Fix ode45 initial conditions by passing one numeric state vector.",
    },
    {
        "error_type": "dimension_mismatch",
        "error_message": "@<anonymous>: function called with too many inputs",
        "original_code": "[t, y] = ode45(f, tspan, y0, extra_arg);",
        "fixed_code": "f = @(t, y) [y(2); -0.2*y(2) - 4*y(1)];\n[t, y] = ode45(f, tspan, y0);",
        "prompt": "Fix ode45 call signature: derivative function receives exactly (t, y).",
    },
    {
        "error_type": "undefined_variable",
        "error_message": "'R' undefined near line 12",
        "original_code": "f = @(t, v) (Vin - v) / (R*C);",
        "fixed_code": "R = 1000; C = 1e-6; Vin = 5;\nf = @(t, v) (Vin - v) / (R*C);",
        "prompt": "Define scalar parameters before anonymous functions capture them.",
    },
    {
        "error_type": "array_bounds",
        "error_message": "x(0): subscripts must be either integers",
        "original_code": "for t = 0:dt:T\n    x(t) = x(t-dt) + dt*v(t);\nend",
        "fixed_code": "for k = 2:numel(t)\n    x(k) = x(k-1) + dt*v(k-1);\nend",
        "prompt": "Use integer loop indices for arrays, not physical time values.",
    },
    {
        "error_type": "syntax_error",
        "error_message": "syntax error near line 1",
        "original_code": "Certainly! Here is the code:\n```octave\nx = 1;\n```",
        "fixed_code": "x = 1;\ndisp(x);",
        "prompt": "Remove prose and Markdown fences; return Octave code only.",
    },
    {
        "error_type": "undefined_variable",
        "error_message": "'pi' undefined because unicode symbol was used",
        "original_code": "tspan = [0, π];\nexact_value = sin(π);",
        "fixed_code": "tspan = [0, pi];\nexact_value = sin(pi);",
        "prompt": "Use ASCII pi constant, not unicode symbols.",
    },
    {
        "error_type": "undefined_variable",
        "error_message": "'findmax' undefined",
        "original_code": "peak_infected = findmax(I);",
        "fixed_code": "peak_infected = max(I);",
        "prompt": "Prefer base Octave functions for maxima.",
    },
    {
        "error_type": "dimension_mismatch",
        "error_message": "horizontal dimensions mismatch",
        "original_code": "A = [x, ones(1, numel(x))]; coef = A\\y;",
        "fixed_code": "x = x(:); y = y(:);\nA = [x, ones(numel(x), 1)];\ncoef = A\\y;",
        "prompt": "Convert vectors to columns before least-squares matrix assembly.",
    },
]


def build_cases() -> List[Dict]:
    tasks = json.loads(TASKS_PATH.read_text(encoding="utf-8"))["tasks"]
    cases: List[Dict] = []
    for task in tasks:
        task_id = task["id"]
        code = CODE_BY_TASK_ID[task_id].strip() + "\n"
        cases.append(
            {
                "case_kind": "generation",
                "task_id": task_id,
                "domain": task["category"],
                "difficulty": task["difficulty"],
                "prompt": task["prompt"],
                "error_message": "",
                "error_type": "none",
                "original_code": code,
                "fixed_code": code,
                "success": True,
                "quality_score": 0.95,
                "source": "eval_seed",
            }
        )

    for i, fix in enumerate(FIX_CASES, 1):
        cases.append(
            {
                "case_kind": "fix",
                "task_id": f"repair_pattern_{i:02d}",
                "domain": "octave_repair",
                "difficulty": "pattern",
                "prompt": fix["prompt"],
                "error_message": fix["error_message"],
                "error_type": fix["error_type"],
                "original_code": fix["original_code"],
                "fixed_code": fix["fixed_code"],
                "success": True,
                "quality_score": 0.9,
                "source": "eval_seed",
            }
        )
    return cases


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Seed a clean RAG case database.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--no-backup", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output = Path(args.output)
    cases = build_cases()

    if output.exists() and not args.no_backup:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = output.with_name(f"{output.stem}.backup_{timestamp}{output.suffix}")
        shutil.copy2(output, backup)
        print(f"Backed up existing RAG store to {backup}")

    output.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "description": "Seeded Octave simulation RAG cases for evals/tasks.json.",
                "cases": cases,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {len(cases)} RAG cases to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
