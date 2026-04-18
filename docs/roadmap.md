# Harness Agent — 产品化路线图

> 从研究原型到可交付产品的关键提升方向

---

## 一、自进化系统补全

当前的 nudge + memory 基本闭环已跑通，但要成为真正自进化的 agent，还需要：

### 1.1 GEPA 离线进化流水线

当前状态：`evolution/gepa/` 模块已建（trajectory、mutator、gate），但未接入主流程。

**目标**：在 session 结束后，异步回放对话轨迹，生成变体 prompt，离线评估，选出最优策略写入 memory。

**具体工作**：
- Session 结束时将 `messages` 序列化为 trajectory
- 启动后台 GEPA 进程（独立进程或线程）
- 对 trajectory 中的关键决策点生成 prompt 变体
- 用简化评估器（或直接复用 GLM）打分
- 高分变体通过 `save_memory` 写入，低分变体标记为 anti-pattern

### 1.2 Confidence Gating 接入

当前状态：`evolution/confidence.py` 已建，但未调用。

**目标**：agent 保存 memory 或创建 skill 前先过 confidence gate，区分 AUTO_SAVE / USER_CONFIRM / DISCARD。

**具体工作**：
- 在 `save_memory` 和 `skill_manage` 的 execute 中插入 confidence 评估
- USER_CONFIRM 时暂停并询问用户确认
- DISCARD 时静默丢弃并记录到审计日志

### 1.3 Memory Auditor 定期运行

当前状态：`evolution/auditor.py` 已建，但未调用。

**目标**：定期扫描 memory，识别过时、矛盾、冗余条目并清理。

**具体工作**：
- 通过 cron 或启动时触发 auditor
- 检测矛盾记忆（同一 category 下语义冲突）
- 检测过时记忆（created_at 超过 archive_days）
- 生成清理报告，自动或半自动执行

### 1.4 技能生命周期自动化

当前状态：`skill_memory.py` 支持 provisional → verified → degraded → archived 状态流转，但状态转换未自动化。

**目标**：基于使用统计自动升降级技能。

**具体工作**：
- `verified_threshold` 次成功使用后自动从 provisional → verified
- `degraded_threshold` 次连续失败后降级为 degraded
- 超过 `archive_days` 未使用的 verified skill 归档

---

## 二、上下文管理增强

### 2.1 Autocompact 实现

当前状态：`agent/compact.py` 有阈值检查逻辑，但实际压缩策略是空壳。

**目标**：对话接近 token 上限时自动摘要压缩早期消息，保留关键信息。

**具体工作**：
- 实现摘要压缩：提取前 N 条消息 → 调用模型生成摘要 → 替换为单条摘要消息
- 保留最近 K 条消息不压缩（保持对话连贯性）
- 压缩前触发 emergency flush（已实现）
- 微压缩（microcompact）：单条超长消息截断而非整段压缩

### 2.2 Snip Compact — 关键片段保留

**目标**：压缩时识别并保留关键片段（文件路径、错误信息、代码片段），而非纯摘要。

**具体工作**：
- 定义关键片段提取规则（正则或模型判断）
- 压缩后消息 = 摘要 + 保留的关键片段列表

### 2.3 Token 计数精准化

**目标**：用 tiktoken 或 GLM tokenizer 精确计数，替代当前的字符估算。

---

## 三、用户体验

### 3.1 多模态输出

**目标**：支持图片生成、图表渲染、Markdown 渲染。

**具体工作**：
- REPL 中嵌入终端图片渲染（通过 iTerm2 协议或 Sixel）
- 支持 Mermaid/PlantUML 图表输出
- 表格数据的 rich 表格渲染

### 3.2 会话管理

**目标**：多会话、会话恢复、会话搜索。

**具体工作**：
- `session list` / `session switch <id>` / `session resume` 命令
- 会话元数据持久化（标题、时间、token 用量）
- `/history search <keyword>` 搜索历史会话

### 3.3 流式输出

当前状态：模型 caller 有 streaming 支持，但 REPL 未接入。

**目标**：逐 token 输出，实时显示 thinking + text。

**具体工作**：
- REPL 中切换到 streaming 模式
- 实时渲染 thinking（灰色）→ text（正常）
- 中途 tool call 时显示进度

### 3.4 主题与配置

- 支持 light/dark 主题切换
- 用户可自定义 system prompt 补充内容
- 工具启用/禁用开关（不需要 web_fetch 时可关闭）

---

## 四、工程质量

### 4.1 错误恢复

**目标**：tool 执行失败时 agent 能自动重试或回退，而不是直接报错。

**具体工作**：
- tool call 失败后自动重试（可配置次数）
- 不同错误类型不同策略（超时重试、权限错误提示用户、404 跳过）
- agent 级别的 fallback：模型调用失败时切换到 fallback model

### 4.2 日志与可观测性

**目标**：结构化日志、会话回放、性能分析。

**具体工作**：
- 结构化 JSON 日志（tool 调用、token 用量、延迟）
- 会话回放工具：重放任意历史会话
- 每轮延迟分解（模型调用 vs tool 执行 vs 渲染）

### 4.3 安全

- tool 执行沙箱（bash 工具限制危险命令）
- 输入消毒（防止 prompt injection 通过用户消息或 tool 结果注入）
- memory 访问控制（按 category 设置读写权限）

### 4.4 测试覆盖率

- 当前 189 个测试，但 E2E 测试依赖 mock
- 需要：真实 GLM API 的集成测试（可选）、nudge 触发的集成测试、GEPA 的单元测试
- CI/CD：GitHub Actions 自动跑测试 + lint

---

## 五、扩展能力

### 5.1 MCP 生态深度集成

**目标**：开箱即用多个 MCP server。

- 文件系统 MCP（比内置 file tool 更强的批量操作）
- 数据库 MCP（直接查询 SQLite/PostgreSQL）
- GitHub MCP（PR、Issue、Code Review）
- 画布 MCP（Mermaid/Excalidraw 绘图）

### 5.2 插件系统

**目标**：第三方可编写扩展。

- 定义插件接口（自定义 tool、自定义 memory provider）
- 插件发现与加载机制
- 插件沙箱隔离

### 5.3 多模型支持

当前已支持 GLM，可扩展：
- OpenAI / Anthropic Claude（通过统一接口）
- 本地模型（Ollama、vLLM）
- 模型路由：不同任务用不同模型（简单问答用小模型，复杂推理用大模型）

### 5.4 团队协作

- 共享 memory（团队知识库）
- 会话导出/分享
- 角色/权限管理

---

## 六、商业化考虑

### 6.1 分发方式

- **pip install** — 最小分发，开发者友好
- **Docker** — 开箱即用，包含所有依赖
- **桌面应用** — Tauri + Web 前端，面向非技术用户

### 6.2 计量与限流

- Token 用量追踪与配额管理
- 按用户/project 级别的限流
- 成本估算与预警

### 6.3 数据隐私

- 本地优先：所有 memory 存储在用户机器上
- 可选云端同步（端到端加密）
- GDPR/数据合规：一键删除所有数据

---

## 优先级建议

| 优先级 | 方向 | 理由 |
|--------|------|------|
| P0 | 流式输出 | 用户体验最直接的提升，当前等整段输出体验差 |
| P0 | 上下文压缩（autocompact） | 长对话必须，否则 token 爆炸 |
| P1 | GEPA 离线进化 | 核心差异化能力，当前模块已建只差接入 |
| P1 | 会话管理 | 多任务切换是基本需求 |
| P1 | 错误恢复 | 提升稳定性 |
| P2 | 技能生命周期自动化 | 自进化的关键一环 |
| P2 | 安全沙箱 | 上线前必须有 |
| P2 | MCP 生态 | 扩展能力的基石 |
| P3 | 插件系统 | 用户量增长后再做 |
| P3 | 团队协作 | 企业场景再考虑 |
