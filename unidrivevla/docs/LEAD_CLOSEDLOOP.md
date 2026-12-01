# LEAD 闭环评测

使用 [LEAD 固定版本 3764f79](https://github.com/kesai-labs/lead/tree/3764f79698922896638638df8062f2e064034610) 的 CARLA 环境、路线和评分入口。该环境运行传感器和定位；本适配器用 PR10 评测脚本默认的 `tfv6_route_speed`，用模型的 `pred_route` 转向，用预测目标速度和停驶概率控制油门与刹车。UniDriveVLA 在训练环境内启动本地推理服务。

服务要求本仓 PR10 LEAD 配方导出的完整 `last.ckpt`（含 `agent_config`、三路 384×384 相机、六类命令和 PR10 动作头）。旧六相机 checkpoint 不兼容。前端每次发送实测自车状态、路线命令及前/当前/下一目标点，服务返回原生 forward/right 的定时轨迹、10 点空间路线、确定性定时轨迹和速度分布。

启动脚本将 `scripts/infer/unidrivevla_lead_agent.py` 传给 Leaderboard。官方评测器按文件名导入代理，这个入口让 Python 能同时找到官方 `lead` SDK 和本仓的驾驶代理。

启动器检查官方返回的 `Finished` 和 `eligible` 状态，并核对路线数、重复次数以及驾驶分、路线分、惩罚系数。有效的低分或零分会如实保留。

从仓库根目录启动推理服务。若需要迁移 VLM 路径，指向训练使用的相同模型和 tokenizer。

```bash
python -m unidrivevla.closedloop.lead_server \
  --checkpoint /path/to/lead/last.ckpt --device cuda \
  --vlm-path /path/to/trained-vlm
```

新建前端配置文件。

```yaml
server_url: http://127.0.0.1:9001
timeout: 60
```

启动 CARLA 和 traffic manager 后，从 `unidrivevla/` 包目录运行。

```bash
LEAD_ROOT=/path/to/pinned-lead \
CARLA_ROOT=/path/to/carla \
ROUTES=/path/to/official-route.xml \
LEAD_AGENT_CONFIG=/path/to/lead-agent.yaml \
OUTPUT_DIR=/path/to/new-lead-evaluation \
LEAD_PYTHON=/path/to/official-lead-env/bin/python \
LEAD_MODE=standard bash scripts/infer/run_lead.sh
```

使用 Bench2Drive 路线和 devkit 时选 `LEAD_MODE=bench2drive`。评测要求新建输出目录。每个评测进程使用独立的模型服务端口，防止不同路线共享时序状态。真实 CARLA rollout 和官方分数待验收。
