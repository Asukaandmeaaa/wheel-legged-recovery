# Wheel-Legged Recovery

Push recovery and self-righting for wheeled quadrupeds, with training in Isaac Lab and evaluation in MuJoCo.

轮足机器人用 12 个腿关节和 4 个驱动轮应对水平冲击。站立策略负责受推后的平衡。机器人翻倒时，控制器先降低腿部刚度，等机身运动减缓后启动起身策略，再逐步交回站立控制。两套仿真共用同一个[恢复控制器](recovery_training/recovery_controller.py)。

## MuJoCo 演示

两段动图回放同一次 MuJoCo 仿真的状态记录。机器人以箱体和圆柱等简化碰撞体显示。橙色箭头表示施力方向，画面下方显示控制状态、瞬时推力和机身倾角。

**斜向抗推 · 800 N × 0.20 s**　向车头左侧 22.5° 施力后，部分车轮短暂离地，随后机器人重新站稳。

![轮足机器人受到斜向推力后抬轮、调整姿态并重新站稳](docs/media/push-recovery.gif)

**翻倒起身 · 1,000 N × 0.20 s**　向车头左侧 90° 施力后，机器人侧翻，调整腿部姿态并恢复四轮站立。

![轮足机器人在侧向冲击下翻倒，主动起身并重新站稳](docs/media/self-righting.gif)

## 先在 MuJoCo 里运行

仿真、训练和测试需要自备有权使用的机器人资源包。设置 `ROBOT_ASSET_DIR` 指向本地资源目录，以下命令使用 Python 3.10，从仓库根目录执行。默认站姿使用 PD 控制。

```bash
export ROBOT_ASSET_DIR="/path/to/local/robot-assets"
python3.10 -m venv .venv-mujoco
source .venv-mujoco/bin/activate
python -m pip install 'mujoco==3.8.1' 'torch>=2,<3' numpy glfw
python scripts/mujoco_standing.py --nominal
```

在查看器中按方向键施加水平推力，用 `[` 和 `]` 调整大小，按 `R` 重置站姿。无图形界面时可以直接运行单元测试，覆盖力矩限幅、推力波形、站立奖励和恢复控制。

```bash
PYTHONPATH=. python -m unittest discover -s tests -v
```

## 在 Isaac Lab 里训练

站立策略可以从头训练。环境使用 Linux、NVIDIA GPU、Isaac Sim 4.5、Isaac Lab 2.1.1 和 Python 3.10。先安装 Isaac Sim，再把 `ISAAC_SIM_PATH` 指向含有 `setup_conda_env.sh` 的安装目录。训练脚本使用仓库根目录下独立的 `.venv`。

```bash
git clone --depth 1 --branch v2.1.1 https://github.com/isaac-sim/IsaacLab.git runtime/IsaacLab
export ISAAC_SIM_PATH="$HOME/isaacsim"
./scripts/setup.sh
./scripts/python.sh scripts/standing.py \
  --iterations 30000 --num-envs 256 --seed 42 --output runs/standing
```

训练会定期在 `runs/standing/` 保存检查点。完成后，可在已激活的 MuJoCo 环境里加载站立策略。

```bash
python scripts/mujoco_standing.py --checkpoint runs/standing/model_30000.pt
```

## 训练和评估起身策略

演示使用的权重和训练用的起身示范数据需自行准备。训练闭环起身策略时，先用站立检查点和左侧倒、右侧倒、仰卧的示范轨迹训练行为克隆策略，再用 PPO 微调。`scripts/check_getup_references.py` 可检查示范轨迹，数据格式见[示范读取代码](recovery_training/getup_references.py)。

```bash
python scripts/train_getup_bc.py \
  --base runs/standing/model_30000.pt --references /path/to/manifest.json \
  --epochs 10000 --output runs/getup-bc
./scripts/python.sh scripts/getup_reference.py \
  --init runs/getup-bc/bc_10000.pt --iterations 512 --output runs/getup-ppo
```

生成的闭环检查点可用于交互回放和无窗口评估。以下示例从左侧倒姿态启动回放，并另外测试 16 个方向的推力和 8 个随机跌落姿态。评估脚本将逐次结果和汇总写入 JSON。

```bash
python scripts/mujoco_getup_reference.py \
  --checkpoint runs/getup-ppo/reference_00512.pt --start left --early-protection
python scripts/evaluate_recovery_mujoco.py \
  --checkpoint runs/getup-ppo/reference_00512.pt --early-protection \
  --forces 800 --duration 0.20 --directions 16 --drops 8 --output runs/eval.json
```

## 仿真资源与上游代码

通过 `ROBOT_ASSET_DIR` 提供训练用 URDF（`urdf/robot.urdf`）、简化碰撞几何，以及本地配置 `hardware.json`。配置中，`default_joint_pos` 是关节名或正则表达式到默认角度（rad）的映射，`mass_kg` 是整机质量，`motor_curve_file` 是力矩曲线文件的相对路径。`actuators` 为 `legs` 和 `wheels` 分别指定曲线键 `curve`、限矩 `effort_nm` 和限速 `speed_rad_s`。`geometry` 以米为单位提供单腿运动学尺寸和承重时的目标轮心，字段见[站姿几何计算](recovery_training/standing_task.py)。

站立学习器基于 go2w-supermimic 的核心模块（提交 `d4b5c8a`），仓库内保留了用于轮足恢复任务的版本和上游 MIT 许可证。[上游版本](https://github.com/uwvwko-zzz/go2w-supermimic/tree/d4b5c8a82523fbc53d90973260403f493e449f36) · [上游许可证](references/go2w-supermimic/LICENSE)
