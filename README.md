# HopEvidence

针对电影知识图谱的两跳和三跳英文问答。程序保留一个问句的多种关系解释，分别查图。如果不同解释给出的非空答案集合相同，就展示答案和对应证据。如果集合不同，就请用户选择关系。未学过的句式和没有完整路径的问题会暂停作答。

## 运行

用 Python 3.12，在仓库根目录执行下列命令。首次下载需要访问 MetaQA 作者的公开 Google Drive。其他步骤均可离线完成，网页不使用外部接口、密钥或 GPU。

```bash
python -m hop.download
python -m hop.learn
python -m hop.examples
python -m hop.server
```

浏览器将打开 http://127.0.0.1:8842/ 。按 Ctrl+C 停止。选择前 3 个示例，依次观察一条有效路径、多条路径给出同一答案、结果不同需要澄清。第 4 个示例为三跳查询，第 5 个示例中人物与电影同名。可在输入框中编辑英文问题，用一对半角方括号标明一个人名或片名，实体拼写和大小写必须与图谱一致。系统仅匹配已学到的规范化句式。

若下载中断，原命令会验证已完成的文件。也可在[作者的目录](https://drive.google.com/drive/folders/0B-36Uca2AvwhTWVFSUZqRXVtbUE?resourcekey=0-kdv6ho5KcpEXdI2aUdLn_g&usp=sharing)中按 [metaqa.json](metaqa.json) 的相对路径将 20 个文件放入 `data/`，再执行第一条命令核对校验值。无需下载音频或一跳问题。

## 实验与测试

```bash
python -m unittest discover -v
python -m pip install -r requirements.txt
python -m evaluation.run
```

完整复算将重新生成 `results/` 中的同名统计文件和 `local/` 中的本地规则与逐题记录。若要保留自己修改过的统计，请先在独立目录复算。只有最后一条命令需要科学计算库。没有数据时仅跑小图测试，数据检查会标为跳过。完整测试还会用独立 SQLite 查询核对所有候选集合，检查图谱中的证据链，并遮掉未选中的训练答案验证选样结果不变。

| 结果文件 | 读法 |
| --- | --- |
| [main.json](results/main.json) | 原句、改写、两跳、三跳、多解释子集及配对区间。`text`、`first`、`full` 是强制输出时完全答对的题数。`accepted` 和 `wrong` 只统计系统直接作答的题。 |
| [selection.csv](results/selection.csv) | 4 种选样策略，10 个随机种子。`unique_correct` 要求模板只有一条路径且与标注一致。 |
| [missing.csv](results/missing.csv) | 每个种子对去重事实做一次置乱，按 1%、5%、10% 向下取整删除相应前缀。`only_omissions` 为预测是金标准真子集的直接回答数。`n_`、`accepted_`、`wrong_` 后缀按原始参考答案数分为 1、2–5、6–10、11–20 和 21 以上五组。 |
| [transfer.json](results/transfer.json) | 不用配对的字符近邻和五折句式隔离对照。严格模式对全部未见句式拒答。 |
| [homonyms.json](results/homonyms.json) | 给定参考关系路径，比较每步排除起点和从第二步才排除起点的差异。 |

本地 `local/test.jsonl.gz` 和 `local/dev.jsonl.gz` 用 `hop` 和 `line` 关联源题，行号从 1 开始。在线问答只读取图谱、规则和示例问句，不加载参考答案或评测记录。

## 实验协议

1. [图谱与路径](hop/graph.py)只取人物、年份、类型、语言涉及的六类事实，去重后共 104,430 条。候选语法包含 21 条两跳和 18 条三跳路径，联合搜索，不向推理程序提供题型和跳数。第一步允许人名和片名相同。第二步起，每步排除与起点同名的字符串。这项处理来自检查开发集和测试集的同名案例。
2. [输入](hop/corpus.py)按行检查所有原句与改写的实体、答案是否对应。训练时，先按实体占位后的原句分成 360 组。[选样器](hop/selection.py)先随机查询每组一个答案集合，对仍有歧义的组，从后续至多 32 个无标签实体中找出预测集合分歧最大者再查询一次。并列取置乱后靠前者。训练集所有 233,176 个原句与改写的配对关系都参与了[句式索引](hop/learn.py)构建，443 指主种子下用于筛选路径的答案集合数。
3. 对每条训练配对，将原句组的所有幸存路径各计一票给对应改写句式。强制输出时优先采用票数较多的路径，并列按角色元组的字典序。实际问答使用[集合一致性](hop/decision.py)，保留每个答案的一条证据。标准题型仅作事后诊断。主种子 202612，其他种子见 [replicate.py](evaluation/replicate.py)。
4. 主实验把同一题的原句与机器改写视为一对。强制输出正确 28,973/29,146。选择性作答直接回答 28,741 题，405 题需要澄清。已直接作答的题中未观察到错答。按 1,230 个改写句式做 10,000 次整组有放回重采样，区间使用 2.5% 与 97.5% 分位数。覆盖率的分母是全部题目，条件错误率的分母是直接作答的题目。
5. 测试改写的规范化形式均在训练配对里出现过。五折对照把规范化字符串的 SHA-256 解释为整数并对 5 取余，移除原句或改写落入当前折的训练对，重新学习。对未见句式，另用词内字符 3 至 5 元组 TF-IDF 的余弦最近邻作诊断，得分按 12 位小数比较，并列取字典序首项。这个替代方案没有接入正式网页。
6. 结论依赖候选路径覆盖、问题配对和图谱完整性。模拟移除约 1% 的事实后，已答题的完全匹配错误率平均为 10.39%。评测依据是 MetaQA 参考集合，不能用于判断现实中电影资料是否准确。回答正确也不保证恢复了提问者的原始关系意图。

## 数据与引用

Zhang Y, Dai H, Kozareva Z, Smola A J, Song L. [Variational Reasoning for Question Answering with Knowledge Graph](https://doi.org/10.1609/aaai.v32i1.12057). AAAI, 2018, 6069–6076.

使用 [MetaQA](https://github.com/yuyuz/MetaQA) 的图谱、Vanilla 和 NTM 两跳及三跳文本。作者发布包内的 LICENSE.txt 为 [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)，其中还说明了 MovieQA / WikiMovies 来源。仓库提供下载清单、实现和汇总指标，不包含源数据、训练所得句式文件或逐题答案。网页示例由本地程序从官方测试文件提取。
