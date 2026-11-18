# egg_encoder_future 部署

`deploy_egg_encoder_future.py` 基于用户提供的连续H30部署脚本修改，可单独复制到机器人机器运行。模型服务位于训练机器，客户端只依赖 numpy、opencv-python、h5py、openpi-client 和 xRocs，不需要安装训练代码。

训练机器启动已完成的 checkpoint：

```bash
uv run scripts/serve_policy.py policy:checkpoint \
  --policy.config=egg_encoder_future \
  --policy.dir=checkpoints/egg_encoder_future/egg_encoder_future_H11_stride5/19999
```

机器人机器运行（将HDF5参数替换为该机器上egg示范的实际路径）：

```bash
python deploy_egg_encoder_future.py \
  --policy-host 10.10.253.198 --policy-port 8000 \
  --image-order rgb \
  --init-pose-h5 /path/to/egg/trajectory.hdf5
```

当前仓库可读到的egg原始示范之一是 `/home/ps/dataset/egg/1016_174003/trajectory.hdf5`；机器人机器上的复制位置需要通过 `--init-pose-h5` 指定。原脚本硬编码的square路径已移除，初始帧索引仍默认10，可用 `--init-pose-index` 覆盖。初始夹爪目标仍取HDF5的master标量指令，或由 `--initial-right-gripper-command` 明确指定。

相对附件的修改：

| 项目 | 附件中的square H30 | 当前egg脚本 |
| --- | --- | --- |
| 历史长度 | 30 | 11 |
| 采样间隔 | 1帧 | 5帧 |
| 观测时刻 | `[t−29,…,t]` | `[t−50,t−45,…,t]` |
| 客户端触觉输入 | `[30,9]` | `[11,9]` |
| Prompt | 抓蓝色方块并插孔 | 从秤上抓起鸡蛋放入粉色盘子 |
| 初始姿态路径 | 默认square HDF5 | 必须显式指定egg HDF5 |
| 服务说明与日志 | 连续30帧square模型 | `egg_encoder_future`，每点间隔0.167秒，覆盖1.667秒 |
| 日志/线程标识 | square | egg |

历史以时间戳采样，控制循环即使达不到30Hz，也会把触觉插值到训练的固定时间网格。episode开始时重复第一帧；当前帧位于最后一行。三指顺序为拇指、食指、中指，每指 `Fx,Fy,Fz`，沿用附件的原始力解算。

`future_tactile`、未来mask和预测噪声属于训练辅助分支，客户端都不发送。正常部署 `egg_encoder_future` 时使用默认触觉模式。附件的 `--no-tactile` 选项保留，仅用于另外部署的纯视觉egg checkpoint对照。

图像顺序仍需与egg训练图像一致：训练为RGB时用 `--image-order rgb`；若实际转换器把BGR数值写入训练图像，则使用 `bgr`。客户端不做模型归一化和delta action还原，由服务端使用当前checkpoint资产完成，返回的动作是物理单位下的绝对关节目标。

动作chunk仍为50步，控制频率默认30Hz，每10个控制tick请求新chunk；推理阻塞时后台线程继续采样及执行动作。SDK调用、夹爪状态约定、过期动作过滤和其他网络配置沿用附件。

离线检查覆盖11点时间网格、首帧填充、mock机器人与RPC请求、egg任务prompt、历史独立输入、未来数据缺省、后台采样及可选纯视觉模式。未连接真实机器人。
