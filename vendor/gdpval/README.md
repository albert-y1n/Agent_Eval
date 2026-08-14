# GDPval × DeepSeek V4 Flash 复现

本项目以 OpenAI 原版 GDPval gold-set protocol 为主要目标，而不是 Artificial Analysis
GDPval-AA。生成、自动评分及其他需要 LLM 的环节只允许调用 `deepseek-v4-flash`，并硬性
要求 `reasoning.effort=max`。`max` 是本实验的自定义要求，不是原论文统一 setting。

上游资料：

- 原论文：<https://arxiv.org/abs/2510.04374>
- OpenAI 说明：<https://openai.com/index/gdpval/>
- 数据集：<https://huggingface.co/datasets/openai/gdpval>
- 公开评分服务：<https://evals.openai.com/gdpval/grading>
- 公开 Inspect Evals adapter：
  <https://github.com/UKGovernmentBEIS/inspect_evals/tree/main/src/inspect_evals/gdpval>

## 默认复现协议

默认配置是 [config/paper_main.yaml](config/paper_main.yaml)：

- 固定公开的 220-task gold subset：generation 使用 v1 revision
  `a3848a2a812d5d4d0f08003fac3c8eac40805962`，rubric/gold 使用 v2 revision
  `11e7900cdcac61bc4daf59e65feb238acda98fbf`；
- 使用原 task prompt 加公开 Inspect adapter 的原版 suffix，不加入额外 system prompt；
- 不设置会截断复杂任务的低 tool-turn budget；`max_turns=300` 仅作为异常循环的安全上限。
  实测税表任务在第 100 次工具调用时仍处于正常校验阶段，因此 100-turn cap 会系统性制造失败；
- 每题独立生成 3 次，共 `220 × 3 = 660` 个 generation trajectories；
- 开启 web search，并像公开 Inspect adapter 一样在隔离 Docker 中分别提供 Bash、Python、
  LibreOffice 和文档/媒体工具；
- candidate 与 task-writer human gold deliverable 做匿名随机 A/B pairwise comparison；
- judge 获得该任务完整的 `rubric_pretty` 与 `rubric_json`，必须逐项输出证据和命中状态；
- 每个命中项严格使用公开 point value，负分项作为 penalty，A/B 总分由程序复算，winner
  必须与总分一致；缺项、重复项、错误分值或错误 winner 都会被拒绝并要求 judge 重交；
- 每个 generation sample 独立判 3 次，共 `660 × 3 = 1,980` 个 judge trajectories；
- 汇总 win、tie、loss、win rate、win+tie rate、tie=0.5 preference score 和 task-level
  bootstrap 95% CI；
- 所有 generation/judge LLM 请求均为 `deepseek-v4-flash`、
  `reasoning.effort=max`，并采用 DeepSeek V4 Flash 官方 agent benchmark 的
  `temperature=1.0`、`top_p=0.95`。

这与论文 headline experiment 的 `3 samples × 3 graders` 结构和 candidate-vs-human gold
比较对象对齐。需要明确：论文公开的是职业专家盲评结论，并没有把“v2 public rubric 逐项
打分后严格求和”公布为 headline 人类专家的决策公式；公开 Inspect adapter 走的也是 OpenAI
grading service。因此，本项目按你的要求把 v2 public rubric 的 point sum 定义为本地明确、
可审计的评分逻辑，但它仍是 `proxy`，不能冒充论文官方 headline 或官方 automated grader。

当前公开 grading snapshot 的 220 个任务都有完整 rubric，但只有 185 个任务公开了
task-writer human deliverable；另外 35 个任务没有公开 gold 文件。本 runner 对 185 个任务
报告 candidate-vs-human win/tie/loss，对全部 220 个任务报告 absolute public-rubric score。
缺 gold 的 35 个任务绝不会用空目录伪装成人类答案，也不会混入 pairwise win rate。

公开 rubric 与 human deliverable 是 2026-02-10 发布的 v2 数据；公开 Inspect adapter 固定的
generation 数据是 2025-09-25 的 v1。两个 revision 的 prompt 完全一致，但 v2 对 reference
files 做过变更：157 个任务完全相同，23 个任务只有存储路径/顺序变化，40 个任务的文件内容
集合发生变化。为了不让 judge 用模型生成时没见过的 reference files，本 runner 的 generation
和 judging 都固定挂载 v1 reference files；v2 只提供 rubric 与可用的 human deliverable。这个
不可避免的 v1/v2 差异会逐 task 写入 run manifest，不能隐去或宣称与官方私有 grader 等价。

若需要最接近 headline protocol 的最终分数，可用 `gdpval human-packets` 生成盲评包，交给
对应职业专家按 rubric 评分，再由 `gdpval human-report` 汇总。

## 已知偏差

- DeepSeek V4 Flash 不在原论文模型列表中。
- `reasoning.effort=max` 是本实验要求；论文报告的是其参评模型对应的 reasoning/scaffolding
  设置，不能称为“官方 DeepSeek setting”。
- OpenAI 模型原运行使用 web search、code interpreter 和 background sampling；本 runner
  用可复现 Docker shell 替代 code interpreter。
- DeepSeek 当前按 text-only 路径运行，视觉版式只能通过 OCR、渲染、文本抽取和程序化检查
  间接评估。
- DeepSeek rubric judge 与原论文人类专家或实验 automated grader 的校准并不等价。
- v2 public human gold 只有文件、没有 human final-text 字段；candidate final text 又必须按
  benchmark 要求参与评分，因此虽然 A/B 位置随机且不标身份，也不能保证来源完全不可识别。

所有偏差都会写入 `run_manifest.json` 和评分报告。

## 安装与准备

```bash
cd GDPval
uv sync
printf '%s\n' 'DEEPSEEK_API_KEY=<your-key>' > .env
chmod 600 .env
uv run gdpval download
uv run gdpval build-image
uv run gdpval doctor --online
```

Dockerfile 的包集合与公开 adapter 对齐；为适应当前网络，Debian 和 PyPI 默认使用清华镜像，
PyTorch CPU wheel 仍来自官方 PyTorch index。可在 `docker build` 时覆盖对应 build args。

`.env`、数据快照和运行结果都被 `.gitignore` 排除；日志不会记录 Authorization header。

## Smoke test

```bash
./scripts/smoke.sh
```

Smoke 配置只跑 1 个 task、1 个 generation sample、1 次 rubric judge，用于检查 API、Docker、
文件导出和 trajectory 审计。

## 完整运行

```bash
./scripts/run_full.sh --run-id deepseek-v4-flash-paper-main-max
```

或分阶段：

```bash
uv run gdpval run --run-id deepseek-v4-flash-paper-main-max
uv run gdpval grade --run deepseek-v4-flash-paper-main-max
uv run gdpval report --run deepseek-v4-flash-paper-main-max
```

运行可恢复：相同 run ID 下，已成功任务会跳过，失败重试会写入新的 `attempt_NNN`，不会
覆盖旧轨迹。runner 会核对 config hash、有效源码 hash、两个 dataset revision、任务选择和
Docker image digest；任何一项变化都会拒绝续跑，必须使用新的 run ID。`__pycache__`/`.pyc`
不会进入源码 hash，因此普通 import 或 `compileall` 不会误伤恢复。

## 输出与 trajectory

```text
runs/<run_id>/
├── run_manifest.json
├── replicate_001/tasks/<task_id>/attempt_001/
│   ├── task.json
│   ├── trajectory.jsonl
│   ├── trajectory_artifacts/
│   ├── final.txt
│   ├── deliverable_manifest.json
│   └── deliverable_files/
├── submissions/replicate_001/
├── grading/deepseek-v4-flash/
├── human_review/
└── reports/
    ├── trajectory_index.jsonl
    ├── trajectory_summary.json
    ├── deepseek_judgments.jsonl
    └── deepseek_grade_report.json
```

每个 trajectory 保存完整 prompt、Responses API request/response、reasoning、usage、模型实际
版本、工具调用、未截断 stdout/stderr artifact、final text 和交付文件 SHA-256。执行
`gdpval report` 会重算哈希并检查 JSONL 序号连续性。

## 报告最终数字前检查

1. 220 个任务 × 3 samples 全部成功。
2. 每个 sample 有 3 个有效 rubric judgments；pairwise report 明确记录 public-gold task
   coverage，缺 gold 的任务只进入 absolute-rubric report。
3. 所有 LLM request 都是 `deepseek-v4-flash` 且 `reasoning.effort=max`。
4. generation 阶段从未挂载 gold deliverable 或 rubric。
5. A/B assignment 隐藏 candidate/human 身份，并检查 position diagnostics。
6. trajectory audit 为 `ok: true`。
7. DeepSeek 自动评分明确标注为 proxy；只有符合职业匹配盲评协议的人工评分才可与论文
   headline result 做严格比较。
