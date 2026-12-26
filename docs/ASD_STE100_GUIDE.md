# Rocket Landing RL System — ASD-STE100 Guide

This guide explains the reinforcement learning rocket landing system.
It uses ASD-STE100 Simplified Technical English rules.

## 1. Glossary

| Term | Definition |
| :--- | :--- |
| **Observation** | A list of 8 numbers that describe the rocket state. |
| **Action** | One engine command that the agent sends to the simulator. |
| **Reward** | A number that tells the agent if a step was good or bad. |
| **Reward Shaping** | A change to the reward formula that guides agent training. |
| **Policy** | The neural network that maps an observation to an action. |
| **PPO** | Proximal Policy Optimization. A training algorithm that updates the policy in small steps. |
| **Episode** | One complete flight from spawn to landing, crash, or timeout. |
| **Wrapper** | A Python layer around the environment that modifies rewards. |
| **Reward Hacking** | When the agent exploits a reward rule instead of landing. |
| **Overfitting** | When the agent memorizes one narrow condition too tightly. |
| **Curriculum** | Training in ordered stages from easy goals to strict goals. |

## 2. The 8 Observation Numbers

The simulator returns 8 numbers on each frame.

| Index | Name | Meaning |
| :--- | :--- | :--- |
| 1 | `x` | Horizontal position relative to the pad center. |
| 2 | `y` | Vertical height above the pad surface. |
| 3 | `vx` | Sideways speed. Positive values move right. |
| 4 | `vy` | Vertical speed. Negative values move down. |
| 5 | `angle` | Rocket tilt angle in radians. Zero is upright. |
| 6 | `omega` | Angular speed of rotation. |
| 7 | `left_leg` | `1.0` when the left leg touches the ground. Otherwise `0.0`. |
| 8 | `right_leg` | `1.0` when the right leg touches the ground. Otherwise `0.0`. |

## 3. The 4 Actions

The agent selects 1 action on each frame.

| ID | Name | Effect |
| :--- | :--- | :--- |
| 0 | `NONE` | All engines stay off. |
| 1 | `LEFT` | Fires the left side thruster. |
| 2 | `MAIN` | Fires the main bottom engine. |
| 3 | `RIGHT` | Fires the right side thruster. |

## 4. The Neural Network

1. The system uses `MlpPolicy` from Stable-Baselines3.
2. The policy takes the 8 observation numbers as input.
3. Two hidden layers process the numbers.
4. Each hidden layer has 64 neurons.
5. The output layer produces probabilities for the 4 actions.
6. During evaluation, the agent picks the action with the highest probability.

## 5. How Reward Shaping Counts

The environment computes a score called potential, written as `Phi(s)`.
A good state gives a higher `Phi(s)` value.

Suppose the rocket starts at a bad state:

- Distance penalty: `-50`
- Speed penalty: `-40`
- Tilt penalty: `-10`
- Total potential at frame 1: `-50 - 40 - 10 = -100`

Suppose the rocket moves closer and slows down on frame 2:

- Total potential at frame 2: `-97`
- Improvement between frames: `-97 - (-100) = +3`
- Fuel cost on frame 2: `-0.3`
- Final frame reward: `+3 - 0.3 = +2.7`

The agent gets `+2.7` only because its state improved.

## 6. How PPO Updates the Policy

1. Run the rocket in the environment to collect flight data.
2. Measure the reward earned after each action.
3. Compare actual rewards against the value network prediction.
4. Increase the probability of actions that performed better than expected.
5. Decrease the probability of actions that performed worse than expected.
6. Clip the update size so one bad batch does not break the policy.
7. Repeat this loop until the average score reaches the target.

## 7. Reward Hacking

A bad wrapper creates **reward hacking**.
The `HoverHackWrapper` gives `+1.0` on every frame when all three rules are true:

- The rocket stays nearly upright (`|angle| < 0.25`).
- The rocket moves slowly (`speed < 0.35`).
- The rocket stays above the pad (`y > 0.25`).

The agent learns a trick.
It hovers in the air for 1000 frames instead of landing.
Hovering collects `+1000` points, which beats a real landing reward of `+200`.

## 8. The Potential-Based Fix

The `FixedPotentialWrapper` removes the hover exploit.
It pays only for improvement between two frames:

```text
reward_delta = 0.5 * (Phi(s_next) - Phi(s_current)) - time_penalty
```

1. If the rocket hovers in one place, `Phi(s_next) - Phi(s_current)` equals `0`.
2. The `time_penalty` (`-0.05` per frame) drains the score each frame.
3. The agent must descend and touch down quickly to maximize reward.

## 9. Curriculum Stages

The system trains through 3 stages in order.

1. **Stage 1 (`proximity`)**: Rewards moving toward the pad center `(0, 0)`.
2. **Stage 2 (`upright`)**: Adds rewards for low tilt, low spin, and leg contact.
3. **Stage 3 (`mistakes`)**: Penalizes hard crashes, near-ground tilt, drift, and wasted fuel.

Each stage loads the saved model from the previous stage.

## 10. How to Verify a Trained Model

Follow these rules to verify every model honestly.

1. Disable all reward wrappers.
2. Use the raw `LunarLander-v3` environment.
3. Set deterministic actions.
4. Run at least 10 episodes (the default script runs 20).
5. Calculate the average raw episode reward.
6. Mark the model as solved when the average score is `>= 200`.

Run this command to evaluate a model:

```bash
.venv/bin/python src/evaluate.py --model models/fixed_potential_seed42.zip --episodes 20
```

## 11. Common Errors and Fixes

| Error | Cause | Fix |
| :--- | :--- | :--- |
| `swig` build failure | Box2D needs `swig` to compile. | Run `sudo apt-get install -y swig`. |
| `LunarLander-v2` not found | Gymnasium v1 removed version `v2`. | Use `LunarLander-v3` in all scripts. |
| Single-run luck | One episode can score high by chance. | Average at least 10 wrapper-off episodes. |
| Hovering timeout | Wrapper pays for staying in one place. | Use `Phi(s') - Phi(s)` and a time penalty. |

## 12. How to Run the 3D Live Viewer

1. Export trajectory data for the browser.

```bash
.venv/bin/python src/export_web_data.py
```

2. Start the local web server.

```bash
python3 web/server.py
```

3. Open `http://localhost:8080` in your browser.
4. Select any scenario tab to replay that flight in 3D.
5. Press `W`, `A`, `D`, or Arrow keys to test manual flight mode.

## 13. How to Run the Blender Scripts

1. Verify that Blender is installed on your machine.

```bash
which blender
```

2. Build the 3D rocket and elevated circular pad scene.

```bash
blender --background --python blender/build_rocket_scene.py -- --out-blend artifacts/rocket_scene.blend
```

3. Import a saved trajectory JSON to animate the flight.

```bash
blender --background artifacts/rocket_scene.blend --python blender/import_trajectory.py -- --trajectory artifacts/trajectories/random_crash.json
```

4. Add `--render` to `build_rocket_scene.py` to save a still render.
