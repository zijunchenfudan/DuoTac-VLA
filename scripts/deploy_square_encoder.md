# square_encoder_span50_stride5 推理

脚本为 `scripts/deploy_square_encoder.py`。可以把该文件单独复制到机器人机器；无需安装训练用的 JAX/OpenPI 模型依赖。机器人机器仍需原脚本已有的 `numpy`、`opencv-python`、`h5py`、`openpi-client` 和 xRocs。

本版本对应当前 `square_encoder` 配置和 `checkpoints/square_encoder/square_encoder_span50_stride5/19999` checkpoint：`dynamic_history_len=11`、stride=5，使用三指Fx/Fy/Fz的11点历史，客户端触觉输入为 `[11,9]`，模型批量输入为 `[B,11,9]`。每指MLP为 `33→256→1024`，仍输出3个token。不适用于直接加载单帧、H15或连续H30 checkpoint。

## 启动

模型服务器，在训练仓库根目录运行：

```bash
uv run scripts/serve_policy.py policy:checkpoint \
  --policy.config=square_encoder \
  --policy.dir=checkpoints/square_encoder/square_encoder_span50_stride5/19999
```

机器人机器，图像训练约定为RGB时：

```bash
python deploy_square_encoder.py \
  --policy-host 10.10.253.198 \
  --policy-port 8000 \
  --image-order rgb
```

如果当前checkpoint的数据集确由cv2解码后直接写入LeRobot RGB图像、没有BGR→RGB转换，应将上面的 `--image-order rgb` 改为 `--image-order bgr`。此时保留JPEG解码得到的BGR数组，使数值通道顺序与那批训练视频一致。本地审查发现这项风险，但缺少同一原始HDF5帧对照，因此脚本要求显式选择，不自动猜测。

原脚本的xRocs路径、配置路径和初始姿态HDF5路径保留为默认值，可覆盖：

```bash
python deploy_square_encoder.py --image-order rgb \
  --xrocs-path /home/eai/Dev/xRocs \
  --robot-config /home/eai/Documents/configuration.toml \
  --init-pose-h5 /home/eai/Data/sim_data/20260515/square/1016_164634/trajectory.hdf5 \
  --init-pose-index 10 \
  --control-hz 30 --exec-steps 10
```

## 执行行为

- 后台线程是prepare之后唯一的SDK调用方，使用 `get_robot_state()` 串行读取关节/触觉、使用 `execute_action()` 下发动作；主线程执行网络推理，避免多线程同时访问同一station。每次推理请求才通过 `get_camera_state()` 读取一次图像，保留附件中的按需相机读取优化，不在每个控制tick编码JPEG。
- 触觉支持65维原始值、5×13原始矩阵、20维转换值、5×4转换矩阵、9维力或3×3力；只做力解算/通道选择，归一化由模型服务使用checkpoint统计完成。
- 每次请求按当前观测时间取 `[t−50/30,t−45/30,…,t−5/30,t]`，发送 `[11,9]`，以线性插值处理读取抖动。这里是跨度50个数据帧、每隔5帧取一次，共11点，不是连续50帧。启动时不足的历史重复本次episode首帧。当前触觉在最后一个位置，图像、当前状态和触觉窗口来自同一次请求的快照。
- 推理期间后台持续采集，并沿上一段50步轨迹继续执行。默认经过10个新轨迹控制tick后发下一次请求。新返回的轨迹替换旧轨迹，不会把每次传感器更新误当作重新推理。
- 预测动作始终位于训练的30Hz时间轴上。按观测至下发的实际耗时跳过已过期位置，并对前7维关节按时间插值、夹爪目标按时间保持。如果实际SDK只能18Hz，可使用 `--control-hz 18`，脚本仍按照30Hz预测轨迹的真实时间取值，不会把30步拉长成1.67秒。降低读取频率会降低真实观测分辨率；插值无法恢复漏掉的触觉瞬态。
- 推理返回时若50步均过期，该段不执行，使用新观测重试。允许首轮JIT预热导致过期；连续3段过期则报错退出。上一段轨迹用完后保持其末目标，继续采集，等待新段。
- `result["actions"]` 必须为有限的 `[50,8]` 绝对物理目标。客户端不再反归一化或反delta；第8维夹爪目标限制到SDK约定的 `[0,1]`。
- 左臂保持后台首次读到的位置，左夹爪默认0，沿用原脚本的约定，可用 `--left-gripper-command` 指定。

## 夹爪状态和时间戳边界

当前训练数据的 `state[7]` 使用同帧专家夹爪目标，存在目标泄漏。默认 `--gripper-state-source last-command` 将最近成功下发的标量放入状态，作为现有checkpoint的近似，不能消除训练数据本身的问题。`--gripper-state-source measured` 可切回原脚本的关节估算方式，适合已有明确匹配测量定义的模型。

准备阶段从HDF5的 `master/end_effector_right_position_align/data` 读取初始夹爪目标，并在回到初始姿态后实际下发一次，从而初始化已知的last-command。如果HDF5没有该标量，可显式传 `--initial-right-gripper-command`。脚本不会把一个没有下发过的假设值当作已执行目标。

SDK接口沿用用户最新附件，当前时间戳使用 `station.get_robot_state()` 的本机接收时间；相机在同一线程中随后读取，读取延迟计入观测年龄。这能消除按不规则循环次数取历史的问题，但不能证明相机和触觉采集时钟已经同步；若SDK提供真实采集时间，应在适配器中使用统一时钟的采集时间。读包中重复的旧硬件数据也需要SDK的时间戳/序列号才能识别。

`--max-sensor-gap` 默认0.2秒，拒绝跨越过大的数据空档插值；`--max-observation-age` 默认0.2秒。具体硬件调用延迟、关节单位及夹爪方向仍须以机器人配置为准。本地验证只使用模拟SDK，没有连接机器人或远端服务。

离线验证，在本仓库中运行：

```bash
.venv/bin/python -m pytest scripts/deploy_square_encoder_test.py -q
```
