# Mini Humanoid Robot

A 15-joint miniature humanoid with a 3D-printable frame, a MuJoCo walking controller and ESP32-S3 bench tests.

**Can small changes to a scripted gait reduce foot slip?** In one 10-second simulation, a learned controller reduced mean foot slip by **66%** and advanced **42% farther**. It also drifted farther sideways. The next control challenge is keeping a straight path without losing those gains.

![CAD views of the neutral pose, bent arms and camera head](cad/full_v1/Full.png)

*From left to right, the neutral assembly, a shoulder and elbow motion study, and the camera mount.*

[Simulation model](simulation/v1/Humanoid.xml) · [Controller](simulation/rl/env.py) · [Evaluation data](docs/evaluation.csv) · [Assembly guide in Korean](docs/Humanoid_Assembly_Guide.pdf)

## Walking experiment

Each leg has hip roll and pitch, knee pitch, and ankle pitch and roll. A one-second reference gait coordinates the ten leg joints. Both controllers share a heading correction. The second controller uses Proximal Policy Optimization (PPO) to add a filtered correction of up to ±5° per joint at 50 Hz.

| Flat-ground evaluation | Reference gait | Reference + PPO |
| --- | ---: | ---: |
| Forward displacement | 194.22 mm | **275.91 mm** |
| Lateral displacement | **3.88 mm** | 20.96 mm |
| Mean body tilt | 1.206° | **0.928°** |
| Mean foot slip speed | 22.454 mm/s | **7.590 mm/s** |
| Fall detected | No | No |

The [evaluation script](simulation/rl/evaluate.py) uses seed 42, a 30 mm/s target and 500 control steps. Slip measures the summed horizontal speed of sole centers that stay in contact across a step. The table compares the baseline with the policy at 81,920 training steps. Each column represents one trial on the original model. Hardware walking and robustness across multiple seeds remain unverified.

### Engineering details

- **Mechanics.** The [V5 foot prototype](cad/foot_roll_v5) adds support opposite the servo horn. The [full-body model](simulation/v1/meshes) adds four arm joints and a neck joint. The prototype is a separate design study.
- **Control.** The policy takes 41 inputs including body orientation, joint states, contact, gait phase and target speed. The [reward function](simulation/rl/reward.py) balances speed tracking, upright posture, alternating support and foot clearance.
- **Training.** The [training curriculum](simulation/rl/train.py) introduces initial velocity disturbances, variable speed targets and changes to mass, actuator limits and friction. The evaluation table uses the same nominal conditions for both controllers.
- **Embedded tests.** Separate Arduino sketches exercise [ankle roll through a PCA9685](firmware/servo_control/ankle_roll_test/ankle_roll_test.ino) and [red marker detection on the XIAO ESP32-S3 Sense](firmware/sense_target/sense_target.ino). The camera sketch issues no motor commands.

## Run the simulation

From the repository root in Windows PowerShell with Python 3.13 installed, create an isolated environment and open the model. The training script uses the Windows file-locking module.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r simulation/rl/requirements.txt
.\.venv\Scripts\python.exe simulation/v1/run.py
```

Press **5** to walk and **Space** to pause. Close the viewer before running the commands below. The first evaluation runs the baseline alone. Training for 40 rounds with four workers schedules 81,920 steps from a fresh start. Subsequent runs resume from the latest local checkpoint.

```powershell
.\.venv\Scripts\python.exe simulation/rl/evaluate.py
.\.venv\Scripts\python.exe simulation/rl/train.py --workers 4 --rounds 40
.\.venv\Scripts\python.exe simulation/rl/evaluate.py
```

**Model scope.** This public edition uses simplified boxes for the MG90S, servo horn and camera board. Their mass values are preserved, but inertia can differ. New runs may differ from the archived results. The repository includes the training code and evaluation history. Trained weights and third-party component CAD files are omitted.

## Project notes

AI tools assisted with development and documentation. The [assembly guide](docs/Humanoid_Assembly_Guide.pdf) covers the broader development project. Page 21 identifies the public components and calibration checks.

[Copyright © 2026 BYUNGJOO. All Rights Reserved.](LICENSE)
