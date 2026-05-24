from src.utils.local_task_templates import build_local_template


def test_mass_spring_template_contains_ode45_and_no_pause():
    code = build_local_template(
        "Simulate a damped mass-spring system with mass 1 kg, damping 0.2 N*s/m, "
        "stiffness 1 N/m, initial displacement 1 m and velocity 0, over 0 to 20 seconds."
    )

    assert code is not None
    assert "ode45" in code
    assert "pause" not in code
    assert "drawnow" not in code


def test_mass_spring_template_parses_spring_constant():
    code = build_local_template(
        "Simulate a damped mass-spring system with mass 1 kg, damping 0.2, "
        "spring constant 4, initial displacement 1, initial velocity 0."
    )

    assert "k = 4;" in code


def test_unknown_prompt_has_no_template():
    assert build_local_template("Explain the history of numerical computing.") is None


def test_rc_template_parses_capacitance_symbol():
    code = build_local_template(
        "Simulate the step response of an RC circuit with R 1000 ohm, C 1e-6 F, "
        "input voltage 5 V, initial capacitor voltage 0, from 0 to 0.01 seconds."
    )

    assert "R = 1000;" in code
    assert "C = 1e-06;" in code


def test_pendulum_template_parses_zero_angular_velocity():
    code = build_local_template(
        "Simulate a small-angle pendulum with length 1 m, gravity 9.81 m/s^2, "
        "initial angle 0.2 rad and zero angular velocity for 10 seconds."
    )

    assert "omega0 = 0;" in code
    assert "tspan = [0 10];" in code


def test_random_walk_template_uses_one_based_arrays():
    code = build_local_template("Simulate a 2D random walk with 1000 steps.")

    assert "randi(4" in code
    assert "x = [0; cumsum(dx)];" in code
    assert "x(0)" not in code
