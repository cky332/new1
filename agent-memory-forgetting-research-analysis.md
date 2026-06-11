# Agent Memory 遗忘机制：研究现状与 A 会选题深度分析

> 调研日期：2026-06-11。方法：5 路并行检索（约 90 次搜索、40+ 一手来源：arXiv 原文、官方 GitHub 源码、官方文档、OpenReview），并对 18 条最关键结论做了 3 票对抗式验证——51/54 票确认、0 条被驳倒；少数数字按验证结果做了修正。自报指标（如 OpenAI 内部评测）已标注限定。

---

## TL;DR

**遗忘是 agent memory 当前最薄弱、且窗口期正在打开的子方向。** 现状一句话：机制上以未经论证的启发式为主（论文与代码经常脱节）；工程上"只增不删"是主流，业界甚至在 2026 年出现路线反转（Mem0 v3 放弃写入时删除）；评测上"该忘的忘了没"直到 2026 年才开始有人测，而一测之下**所有现有系统在多跳遗忘上全军覆没（个位数准确率）**；理论上认知科学有三件现成武器（ACT-R 激活方程、干扰理论、CLS 巩固理论）基本没人系统使用。RL 化记忆管理在 2025H2–2026 爆发但远未收敛，ICLR 2026 专门开了 MemAgents workshop 并把"遗忘的标准化指标"写进 CFP，多篇 2026 综述把 "learned forgetting" 点名为五大开放问题之一。**这是一个"问题已被社区确认、解法几乎空白"的理想发文位置。** 下文给出 5 个具体选题，首推"依赖感知的级联遗忘"（经典 Truth Maintenance × LLM agent memory，有 benchmark 全军覆没的数字做动机）。

---

## 一、现状四层扫描

### 1.1 学术系统：遗忘以启发式为主，论文与实现经常脱节

| 系统（venue） | 遗忘/更新机制 | 实际情况与局限 |
|---|---|---|
| Generative Agents (UIST'23) | 检索分 = recency + importance + relevance（权重均为 1），recency 按 0.995/小时指数衰减 | memory stream **append-only 从不删除**；0.995 是未经消融的启发式 ([arXiv:2304.03442](https://arxiv.org/pdf/2304.03442), [官方仓库](https://github.com/joonspk-research/generative_agents)) |
| MemoryBank (AAAI'24) | 论文称按 Ebbinghaus 曲线 R=e^(−t/S) 概率性丢弃低保持率记忆 | **官方代码写作 `math.exp(-t/5*S)`，运算符优先级使 S 越大忘得越快（与论文方向相反）；且 `enable_forget_mechanism` 默认 False**——主实验不依赖遗忘（[源码已逐字核实](https://github.com/zhongwanjun/MemoryBank-SiliconFriend)） |
| MemGPT/Letta (arXiv'23) | context 满 70% 警告、100% 驱逐约 50% 消息并递归摘要 | 被驱逐消息全部存入 recall storage，**底层只增不减**；"遗忘"只是 context eviction（[arXiv:2310.08560](https://arxiv.org/pdf/2310.08560)）。后续 sleep-time compute 在空闲期重写记忆块（[arXiv:2504.13171](https://arxiv.org/html/2504.13171v1)） |
| Mem0 (arXiv'25) | LLM 在 ADD/UPDATE/DELETE/NOOP 四操作中决策 | DELETE 正确率无单独评测；LoCoMo 成绩被用户质疑难复现（[issue #3944](https://github.com/mem0ai/mem0/issues/3944)） |
| A-MEM (NeurIPS'25) | 新记忆触发邻居"演化"（strengthen / update_neighbor） | **动作空间里没有任何 delete/decay 路径**，网络无界增长（[arXiv:2502.12110](https://arxiv.org/abs/2502.12110), [源码](https://github.com/WujiangXu/A-mem)） |
| Zep/Graphiti (arXiv'25) | bi-temporal 边（valid_at/invalid_at + created_at/expired_at），LLM 矛盾判定后**失效不删除** | 失效完全押注 LLM 判定，无保证；自报 LoCoMo 84% 被修正至 58.44%（注意：修正由竞品 Mem0 团队提出，[zep-papers issue #5](https://github.com/getzep/zep-papers/issues/5)） |
| MemoryOS (EMNLP'25 main, Oral) | 热度 H=α·N_visit+β·L_interaction+γ·R_recency 驱动分层蒸馏 | **论文称 heat-based 淘汰，代码实际调用 `evict_lfu()`**（按访问频率最低整段删除）；LFU 可能误删低频关键长尾（[源码](https://github.com/BAI-LAB/MemoryOS)） |
| HippoRAG 2 (ICML'25) | 持续并入 KG + PageRank 检索 | **无任何 decay/forgetting，KG 只增不减**（[arXiv:2502.14802](https://arxiv.org/abs/2502.14802)） |
| SeCom (ICLR'25) | 构建期去噪（分段 + LLMLingua-2 压缩） | 是"写入时遗忘"，建库后无衰减/冲突更新（[arXiv:2502.05589](https://arxiv.org/abs/2502.05589)） |
| Larimar (ICML'24) | 外挂情景记忆矩阵，α=−1 负向写入即时擦除 | 只作用于外挂记忆，基模型知识不受影响；容量固定（[arXiv:2403.11901](https://arxiv.org/abs/2403.11901)) |
| Titans (Google, arXiv'24-12) | 测试时在线 MLP 记忆 + 数据依赖 forgetting gate α_t（自适应 weight decay）、surprise 驱动 | 标量门控可解释性有限；第三方复现提出质疑（[arXiv:2501.00663](https://arxiv.org/pdf/2501.00663), [Titans Revisited](https://arxiv.org/pdf/2510.09551)） |
| MemoryLLM/M+ (ICML'24/'25) | 固定记忆池随更新指数稀释旧信息；M+ 把被挤出 token 转存长期层（遗忘=分层降级） | 参数化路线，保持范围 20k→160k+ tokens（[arXiv:2502.00592](https://arxiv.org/abs/2502.00592)） |

**三个关键结论：**
1. **append-only 是常态**：Generative Agents、A-MEM、HippoRAG 2 等代表性系统完全没有删除路径。
2. **论文与代码脱节**（MemoryBank 公式疑似写反且默认关闭、MemoryOS 论文 heat 实为 LFU）——侧面说明遗忘机制从未被认真消融，审稿也没人查。
3. 真正有原理支撑的遗忘集中在**参数化路线**（Titans 门控、Larimar 负写入），而**外部记忆路线的遗忘全是启发式**——这正是空白所在。

### 1.2 工程实践：四种模式 + 2026 年的两个戏剧性动向

开源框架与产品中的"遗忘"收敛为四种模式（全部经源码/官方文档核实）：

| 模式 | 代表 | 本质 |
|---|---|---|
| (a) 容量驱动被动驱逐 | LlamaIndex token flush/priority truncate、Letta partial-evict（摘要后留 30%）、Anthropic context editing | 上下文管理，不是记忆删除 |
| (b) LLM 决策式增删 | Mem0 v2 四操作、CrewAI consolidation（相似度>0.85 触发 keep/update/delete）、LangMem RemoveDoc、ChatGPT/Claude memory tool | 把遗忘外包给模型判断，错误率不明 |
| (c) 时间失效 | LangGraph Store 的时钟 TTL（refresh_on_read 续命 + 后台 sweep）、Zep 的语义失效（invalid_at 标记不删除） | 仅 LangGraph 接近经典缓存驱逐闭环 |
| (d) 检索侧"伪遗忘" | score_threshold、recency 排序权重、Mem0 v3 | 数据永存，只是不被召回 |

**动向一：Mem0 v3 路线反转（2026）**——移除 `expiration_date`/`immutable`，从"写入时 ADD/UPDATE/DELETE"改为 **single-pass ADD-only + 检索侧时间重排**：矛盾消解从写入时推到读取时，存储只增不删（[迁移文档](https://docs.mem0.ai/migration/platform-v2-to-v3)、[temporal reasoning 博客](https://mem0.ai/blog/introducing-temporal-reasoning-in-mem0)）。

**动向二：OpenAI "Dreaming" V3（2026-06-04 上线）**——后台进程自动合成并**改写**记忆（如"7 月要去新加坡"行程结束后自动改写为过去时），取代 saved-memories 列表；自报 recall 41.5%(2024)→67.9%→82.8%（内部评测、无公开方法学），同时被多家媒体批评**削弱了 audit trail**（[官方页](https://openai.com/index/chatgpt-memory-dreaming/)、[TechTimes 批评](https://www.techtimes.com/articles/317840/20260605/chatgpt-memory-dreaming-update-openai-rewrites-personalization-engine-limits-audit-trail.htm)）。与此同时，2025 年法院命令曾强制 OpenAI 保留用户已删除对话——**"产品想遗忘、法律要保留、用户要可审计"的三方张力已成现实问题**。

### 1.3 基准评测：三级阶梯，"该忘的忘了没"2026 年才开始被测，且全线溃败

- **第一级（只测记住）**：LoCoMo、MSC、RULER、BABILong、MemBench、MADial-Bench 无 update/冲突维度。LoCoMo 的 446 道 adversarial 题**绝大多数缺金标答案**、整类被惯例性排除，且已成各家营销战场、分数互不可比（[corrected LoCoMo](https://github.com/roampal-ai/roampal)）。
- **第二级（update 入一级维度，但只奖新不罚旧）**：LongMemEval（ICLR'25，knowledge updates + abstention）、BEAM（ICLR'26，至 10M tokens，十能力含 knowledge update/contradiction resolution/abstention）。
- **第三级（显式测遗忘，2025 末–2026）**：
  - **MemoryAgentBench**（ICLR 2026）：四能力之一即 **selective forgetting**（v1 称 conflict resolution）。FactConsolidation 结果：**单跳最佳 HippoRAG-v2 仅 54%，Mem0 18%，Zep 7%；多跳所有系统全部个位数（最高约 7%）**（[arXiv:2507.05257](https://arxiv.org/abs/2507.05257)）。
  - **STALE**（2026-05）：提出 **Implicit Conflict**（"我搬家了"应连带失效旧住址/通勤路线，无显式否定句）与 **Premise Resistance**（拒绝预设过时状态的问题）；最佳模型总体仅 **55.2%**，普遍"检索到了更新证据却不据此行动"（[arXiv:2605.06527](https://arxiv.org/abs/2605.06527)）。
  - **Memora/FAMA**（2026-04）：**FAMA 指标首次对"使用已失效/已删除记忆"扣分**；4 个 LLM + 6 个记忆系统普遍频繁复用失效记忆（[arXiv:2604.20006](https://arxiv.org/abs/2604.20006)）。
  - **PersistBench**（ICML 2026）：测"何时不该用记忆"——cross-domain leakage（中位失败率 53%）与 memory-induced sycophancy（97%）（[arXiv:2602.01146](https://arxiv.org/abs/2602.01146)）。

另有实证研究证明**不遗忘直接伤害性能**：add-all 策略累积 2,400+ 条记忆后医疗推理准确率跌至 13%，选择性管理（248 条）达 39%，并提出 "experience-following" 错误传播现象（[arXiv:2505.16067](https://arxiv.org/abs/2505.16067)）；系统侧研究指出 **TTL 只约束存储年龄、不约束计算足迹**，per-user 无界记忆带来超线性 token 成本（[arXiv:2606.06448](https://arxiv.org/html/2606.06448v1)）。

### 1.4 理论资源：三件现成武器没人系统使用 + 与 unlearning 的本质分界

- **ACT-R 激活方程**：B_i = ln(Σ_j t_j^(−d))（d≈0.5，30 年实证），同时编码 recency+frequency，配 retrieval threshold 与噪声即得概率性遗忘——严格优于 Generative Agents 的单纯指数 recency，但 agent 社区基本没用完整框架。Ebbinghaus 复现研究还表明遗忘是 **power-law 而非指数**（长尾旧记忆衰减放缓），而现有系统几乎全用指数衰减（[Murre & Dros 2015](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4492928/)）。
- **干扰理论 / RIF**：认知科学共识是长时遗忘主因是**干扰而非衰减**（相似记忆竞争检索），Retrieval-Induced Forgetting 还表明检索本身会主动抑制竞争项。当前 agent memory 按独立条目存储、完全不建模条目间干扰——**一片空白**。
- **CLS + 睡眠巩固（SHY）**：遗忘应实现为 episodic→gist 的**有损巩固**而非硬删除；睡眠期全局突触下调 = 周期性批处理去噪。Letta sleep-time、LightMem、SleepGate（2026，处理 proactive interference）刚开始摸索（[arXiv:2603.14517](https://arxiv.org/html/2603.14517v1)）。
- **与 machine unlearning 的分界**（定位论文时的关键论证）：unlearning 与 knowledge editing 在**纠缠参数**上挣扎——表面遗忘、可被 relearning/prompt 攻击恢复、sequential editing 致模型坍塌、不可验证；而 agent 外部记忆是**离散可寻址存储**，删除真实、可审计、天然满足 GDPR。因此 agent memory 遗忘的研究重心不是"擦得干净"，而是 **"忘什么、何时忘、忘了之后如何保持一致"**——这恰是 unlearning 文献无法回答、认知科学理论富集的部分。两个社区目前明显脱节（unlearning 的 MUSE/MIA 评测方法论从未被移植到 memory 层）。

---

## 二、经过验证的 8 个研究空白

| # | Gap | 最硬的证据 |
|---|---|---|
| G1 | **依赖感知/多跳遗忘**：删一条事实须连带修正其派生记忆，无人能做 | MemoryAgentBench 多跳全部个位数；STALE 状态无法传播 |
| G2 | **隐式失效检测与"据更新行动"的鸿沟** | STALE 最佳 55.2%；Memora 普遍复用失效记忆 |
| G3 | **遗忘质量无标准化指标** | MemAgents@ICLR'26 CFP 原句呼吁；FAMA 只罚"用了旧的"，无 utility preservation/删除合规维度 |
| G4 | **learned forgetting 刚起步**：RL 化（MEM1/Memory-R1/Mem-α/AgeMem）爆发但 reward 稀疏、credit assignment 未解 | 综述 [arXiv:2603.07670](https://arxiv.org/abs/2603.07670) 把 learned forgetting 列入五大 open challenges |
| G5 | **可验证删除/审计/合规**：产品自动改写记忆 vs 法律要求保留 vs 用户删除权 | Dreaming V3 audit-trail 争议；Forgetful-but-Faithful 刚提框架（[arXiv:2512.12856](https://arxiv.org/abs/2512.12856)） |
| G6 | **干扰完全未被建模**：所有衰减都是时间函数，没人量化条目间竞争 | 认知科学共识 vs 现状（§1.4） |
| G7 | **系统成本视角**：TTL 不约束计算足迹，无界记忆超线性成本 | [arXiv:2606.06448](https://arxiv.org/html/2606.06448v1) |
| G8 | **投毒后消毒**：攻击基准齐备（MINJA 注入成功率>95%、MPBench），"清除能力"基准为零 | [arXiv:2503.03704](https://arxiv.org/abs/2503.03704)（NeurIPS'25） |

---

## 三、五个 A 会选题建议（按推荐度排序）

### ★ 选题 1：依赖感知的级联遗忘——Truth Maintenance for Agent Memory（最推荐）

- **研究问题**：当一条源记忆被删除/失效时，如何识别并一致地修正依赖它的派生记忆（摘要、反思、推论、用户画像）？
- **为什么是现在**：G1 有最硬的数字（54%→个位数）；STALE 把"失效传播"点名为未解；knowledge editing 社区的 ripple-effect 文献证明这类问题学界买账，但 memory 层无人做。理论上可移植经典 AI 的 **Truth Maintenance System（Doyle 1979）/ ATMS / AGM belief revision**——"老理论 × 新问题"是 A 会经典配方。
- **方法草案**：① 写入时维护 provenance/derivation graph：每条 reflection/summary/inference 记录支持证据集（多数系统的 reflection 管线已有此信息，只是丢弃了）；② 失效时沿图传播：BFS + LLM 三态重验证（仍成立/需修订/需失效），置信度衰减传播；③ 惰性 vs 急性传播的成本权衡（查询时按需重验 vs 写入时全量级联）；④ 与 bi-temporal 标记（Zep 式）结合保留审计轨迹。
- **实验设计**：MemoryAgentBench FactConsolidation（单跳+多跳）、STALE、Memora/FAMA 三个基准；基线：Mem0 v2/v3、Zep/Graphiti、HippoRAG-v2、A-MEM、Memory-R1、long-context GPT-4o；指标：FAMA、多跳遗忘准确率、新提出的 Cascade Consistency（失效后派生记忆一致率）、token 开销。把多跳遗忘从个位数拉到哪怕 40–50% 就是论文级结果。
- **风险与审稿质疑**：(1) "TMS 套壳"→ 回应：经典 TMS 假设依赖关系逻辑精确，LLM 抽取的依赖是噪声软依赖，噪声依赖图上的可靠传播是新问题（需校准实验）；(2) 依赖图维护开销 → 报告成本曲线 + 惰性优化；(3) 依赖抽取质量 → 人工标注子集验证 + 消融。
- **venue/资源**：ICLR 2027 / ACL 2027 / AAAI 2027。纯 API 驱动，无需训练集群，1 人 3–4 个月可完成。

### ★ 选题 2：Forgetting Quality 三维基准与诊断套件（评测路线）

- **研究问题**：如何标准化地度量"该忘的忘了没（Compliance）、不该忘的留住没（Retention/utility preservation）、忘得是否彻底且一致（Propagation & verifiability）"？
- **为什么是现在**：MemAgents CFP 与多篇综述明确呼吁标准化遗忘指标（G3）；现有第三级基准各占一角（STALE 测隐式失效、FAMA 罚用旧、PersistBench 测情境恰当性），但**没人测：用户显式删除指令的合规执行、删 A 不伤 B 的 utility preservation、删除后的对抗式残留探测、投毒后消毒（G8 完全空白）**。
- **方法草案**：事实演化图驱动的受控对话生成管线（每个事实带生命周期：创建→修订→失效/删除指令）；四场景：显式删除、隐式失效、级联失效、投毒清除；**把 unlearning 的 MUSE/MIA 方法论移植到 memory 层**（删除后用直接问/改写问/多跳问/越狱问探测残留，要求行为与 never-seen 基线不可区分）——明确填补两个社区的脱节。
- **实验设计**：评测 10+ 系统（Mem0 v2/v3 对照特别有故事性——正好检验"写入时删除 vs 读取时过滤"两条路线、Zep、Letta、LangMem、MemoryOS、A-MEM、HippoRAG-2、Memory-R1、FadeMem、long-context 基线）。
- **风险与质疑**：(1) benchmark 拥挤（STALE/Memora/BEAM 已占位）→ 差异化必须钉死在"操作级删除质量 + 对抗探测 + 投毒消毒"三个无人区；(2) LLM 生成数据质量 → 专家验证子集 + 发布生成管线；(3) 借鉴本领域复现乱象（LoCoMo 缺金标、Zep 84%→58.44% 争议、Mem0 复现 issue），把"严格可复现协议"本身做成卖点。
- **venue**：NeurIPS 2027 D&B / ACL 2027（资源类）。API 驱动，评测成本约数千美元量级。

### 选题 3：干扰 vs 衰减——agent 记忆退化的实证归因 + 干扰感知机制

- **研究问题**：agent 长程记忆失败的主因究竟是衰减/容量，还是相似记忆间的**干扰**？若是后者，按时间衰减设计的所有现有遗忘机制都在治错病。
- **方法草案**：① 受控实证：固定信息量，系统操纵相似邻居密度/时间间隔，分离 interference 与 decay 对检索失败的贡献（认知心理学实验范式移植）；② 机制：ACT-R 完整方程（含 **fan effect**——ACT-R 对干扰的原生建模）+ RIF 式检索后抑制（胜出记忆降权其近邻竞争者）；③ 用 power-law 替换指数衰减的消融。
- **实验设计**：LoCoMo/LongMemEval/MemoryAgentBench + 自建受控集；基线同上；卖点是"反直觉实证发现 + 简单有效机制"，ACL/EMNLP/NeurIPS 都吃这一型。已有旁证：库从 248 条涨到 2,400 条精度 39%→13%（[arXiv:2505.16067](https://arxiv.org/abs/2505.16067)）更像干扰而非容量问题；SeCom 证明去噪即提分。
- **风险**：效应量可能不够大；需要严格的归因实验设计（这恰是大多数 memory 论文不会做的，做好了就是壁垒）。

### 选题 4：可验证遗忘协议——审计友好的记忆删除（治理交叉路线）

- **研究问题**：在 LLM 自动巩固/改写记忆（Dreaming V3 式）的前提下，如何向用户/监管证明"一条记忆及其全部影响已被清除"（检索索引、派生摘要、缓存、in-context 残留）？
- **方法草案**：append-only 操作日志 + 删除证书（密码学承诺）；行为级验证：删除后系统对 probe 集（直接/改写/多跳/对抗）的行为与 never-seen 对照统计不可区分（MIA 思想移植）；与级联失效（选题 1）天然耦合。
- **为什么是现在**：Dreaming V3 audit-trail 争议 + 法院强制保留 + GDPR Art.17；PersistBench 中 ICML 2026 证明顶会接受此类题；Forgetful-but-Faithful 只是早期提案，无人做协议+验证闭环。
- **风险**：偏系统/安全，AI 会审稿人可能嫌"不够 ML"→ 把统计检验与行为验证做成核心、密码学部分轻量化；或考虑同时准备 S&P/CCS 备选。

### 选题 5：遗忘策略学习的 credit assignment（RL 路线，谨慎进入）

- **研究问题**：DELETE 操作的收益是延迟且反事实的（删错很久后才暴露），如何为遗忘操作设计 per-operation reward？
- **方法草案**：反事实评估——保留 tombstone/影子库，定期 rollout "若未删除检索质量如何"，转化为操作级 reward；或离线偏好学习（DPO 式）替代 on-policy RL 降成本。
- **风险（高）**：**赛道已拥挤**——Memory-R1、Mem-α、AgeMem、MEM1 已占主位，Mem-T/Fine-Mem 正在补 reward 致密化，2026 下半年投稿撞车概率大；且需要训练资源（8×A100 量级）。除非你有 RL 基础设施和独特的 credit assignment 想法，否则优先选题 1–3。

---

## 四、执行层建议

**Venue 与时间线（2026-06-11 起算；日期按历史规律估计，以官网为准）：**

| 目标 | 截稿（约） | 距今 | 适配选题 |
|---|---|---|---|
| AAAI 2027 | 2026-08 上中旬 | ~2 个月 | 仅评测/实证类来得及（数据已有才冲） |
| **ICLR 2027** | 2026-09 下旬 | ~3.5 个月 | **选题 1/3 的首选窗口** |
| ARR → ACL 2027 | 2026-10 起各轮 | 4+ 个月 | 选题 1/2/3 |
| ICML / IJCAI 2027 | 2027-01 | 7 个月 | 全部 |
| NeurIPS 2027（主会+D&B） | 2027-05 | 11 个月 | 选题 2 基准的从容选择 |
| MemAgents 类 workshop | 滚动 | — | 先发 4 页占位 + 收集社区反馈 |

**CCF 目录提醒**：若你单位严格按 CCF 目录认定"A 会"——NeurIPS、ICML、AAAI、IJCAI、ACL 是 CCF-A；**EMNLP/NAACL 在 2022 版目录中是 B 类；ICLR 长期不在 2022 版目录内**（多数单位自行视同顶会，新版目录是否调整请按你单位认定为准）。这会直接影响投稿目标排序。

**启动路径（前 3 周）**：复现 MemoryAgentBench 的 FactConsolidation + STALE 上的 Mem0/Zep/HippoRAG-v2 基线。本领域评测协议混乱（LoCoMo 缺金标、84%→58.44% 争议），复现过程本身大概率产出可写进论文的观察；同时这是审稿人必查的基线集。

**资源评估**：选题 1/2/3/4 均为 API 驱动（数百到数千美元推理成本），单人 + 导师 3–6 个月可成；选题 5 需 RL 训练集群。

**写作定位**：审稿人池大概率来自 MemAgents workshop 社区——引用对齐 2026 综述的术语（memory dynamics / learned forgetting / selective forgetting），把"unlearning（参数）vs memory forgetting（外部存储）"的分界写进 related work 首段，能有效避免被错配给 unlearning 审稿人打分。

---

## 五、关键文献速查

**基准**：MemoryAgentBench [arXiv:2507.05257](https://arxiv.org/abs/2507.05257)（ICLR'26）· STALE [arXiv:2605.06527](https://arxiv.org/abs/2605.06527) · Memora/FAMA [arXiv:2604.20006](https://arxiv.org/abs/2604.20006) · PersistBench [arXiv:2602.01146](https://arxiv.org/abs/2602.01146)（ICML'26）· BEAM [arXiv:2510.27246](https://arxiv.org/abs/2510.27246)（ICLR'26）· LongMemEval [arXiv:2410.10813](https://arxiv.org/abs/2410.10813)（ICLR'25）
**遗忘机制**：FadeMem [arXiv:2601.18642](https://arxiv.org/abs/2601.18642) · FSFM [arXiv:2604.20300](https://arxiv.org/abs/2604.20300)（遗忘四分类）· SleepGate [arXiv:2603.14517](https://arxiv.org/html/2603.14517v1) · LightMem [arXiv:2510.18866](https://arxiv.org/html/2510.18866v1)
**RL 化记忆管理**：Memory-R1 [arXiv:2508.19828](https://arxiv.org/abs/2508.19828) · Mem-α [arXiv:2509.25911](https://arxiv.org/abs/2509.25911) · MEM1 [arXiv:2506.15841](https://arxiv.org/abs/2506.15841) · AgeMem [arXiv:2601.01885](https://arxiv.org/abs/2601.01885)
**综述/Position**：Memory in the Age of AI Agents [arXiv:2512.13564](https://arxiv.org/abs/2512.13564) · Mechanisms/Evaluation/Frontiers [arXiv:2603.07670](https://arxiv.org/abs/2603.07670)（五大挑战含 learned forgetting）· Anatomy of Agentic Memory [arXiv:2602.19320](https://arxiv.org/abs/2602.19320)（评测地基脆弱）
**安全/治理**：MINJA [arXiv:2503.03704](https://arxiv.org/abs/2503.03704)（NeurIPS'25）· MPBench [arXiv:2606.04329](https://arxiv.org/html/2606.04329) · Forgetful but Faithful [arXiv:2512.12856](https://arxiv.org/abs/2512.12856)
**实证**：How Memory Management Impacts LLM Agents [arXiv:2505.16067](https://arxiv.org/abs/2505.16067) · 系统成本 [arXiv:2606.06448](https://arxiv.org/html/2606.06448v1)
**社区**：MemAgents Workshop @ ICLR 2026 [CFP](https://sites.google.com/view/memagent-iclr26/)（"standardized metrics for memory usage and forgetting"）
