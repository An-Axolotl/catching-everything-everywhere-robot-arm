# Catching Everything Everywhere: Robot Arm

Sim-to-real reinforcement learning for catching thrown objects with a dexterous hand on a robot arm. The policy is trained in Isaac Gym and runs on a UFactory xArm6 with a LEAP Hand, using an Intel RealSense depth camera to track the incoming object.

<p align="center">
  <img src="media/real_catch.gif" height="440" alt="xArm6 + LEAP Hand catching a thrown die"><br>
  <em>xArm6 + LEAP Hand catching a thrown die (<a href="media/real_catch.mp4">mp4</a>).</em>
</p>

<p align="center">
  <img src="media/sim_catch_objects.gif" width="840" alt="Parallel Isaac Gym environments catching thrown everyday objects"><br>
  <em>Parallel Isaac Gym environments catching thrown everyday objects: pans, mugs, pears and more (<a href="media/sim_catch_objects.mp4">mp4</a>).</em>
</p>

This is a minimal release for running a trained policy on the real robot: the catching task (`Overhand`), the policy runner, the robot model and the ROS nodes for the arm, hand and camera. Training code and other tasks are not included.

## Hardware

<p align="center"><img src="media/setup.jpg" width="420"></p>

| part | details |
|---|---|
| Arm | UFactory xArm6 (Ethernet) |
| Hand | LEAP Hand, 16 Dynamixel motors over USB, via the [LEAP Hand API](https://github.com/leap-hand/LEAP_Hand_API) ROS node |
| Camera | Intel RealSense depth camera; each frame is background-filtered to find the object |
| Compute | Ubuntu, ROS 1 Noetic, one NVIDIA GPU |
| Rates | policy 60 Hz, object tracking 30 Hz |

## Repository

```
isaacgymenvs/tasks/overhand.py     catching task; with real=True it reads and commands the robot over ROS
isaacgymenvs/train.py              policy runner (train / test / real)
isaacgymenvs/cfg/                  Hydra configs
sim2real/joint_control.py          xArm6 ROS node
sim2real/camera_depth.py           RealSense depth filtering and object tracking
assets/                            robot URDF, meshes and ball object set
rl_games/                          vendored RL library
scripts/run_real.sh                launch a trained policy on the real robot
```

## Installation

Requires Python 3.8, a CUDA GPU, [Isaac Gym Preview 4](https://developer.nvidia.com/isaac-gym) and ROS 1.

```bash
conda create -n catch python=3.8 && conda activate catch
cd /path/to/isaacgym/python && pip install -e . && cd -
pip install -e . && pip install -e rl_games && pip install -r requirements.txt
pip install urdfpy pynput trimesh opencv-python pyrealsense2 xarm-python-sdk
pip install "git+https://github.com/facebookresearch/pytorch3d.git"
pip install "git+https://github.com/wrc042/TorchSDF.git"   # may need IGNORE_TORCH_VER=1
```

## Running on the robot

1. Copy a training run into `isaacgymenvs/runs/<RUN_NAME>/` with `Overhand.yaml` and `nn/CatchXArm.pth`. No checkpoint is included.
2. Start the hardware nodes, each in its own terminal:
   ```bash
   roscore
   # start the LEAP Hand API node (leaphand_node)
   python sim2real/joint_control.py
   cd sim2real && python camera_depth.py --publish
   ```
3. Run the policy (`HEADLESS=True` to skip the viewer):
   ```bash
   RUN_NAME=<RUN_NAME> ./scripts/run_real.sh
   ```

Before the first run, set the xArm IP in `sim2real/joint_control.py` and `isaacgymenvs/tasks/overhand.py`, calibrate the camera pose (`view` in `sim2real/camera_utils.py`) and set the hand's serial port in the LEAP Hand API node. Keep the e-stop within reach; the policy moves fast.

To check a checkpoint in simulation, run `task=Overhand` with `+real=False`.

## Acknowledgements

Built on [IsaacGymEnvs](https://github.com/isaac-sim/IsaacGymEnvs) and [rl_games](https://github.com/Denys88/rl_games).

## License

MIT. IsaacGymEnvs-derived files keep their BSD-3 notice (`LICENSE-ISAACGYMENVS`), rl_games is MIT (`rl_games/LICENSE`), and asset licenses are in `assets/licenses/`.
