# full_shared 实验交接文档

> **范围**：nuScenes 数据扩展、组件消融与统一评测。以当前 `main/full_shared` 实现为准。

## 1. 分支与当前实现

> **环境配置**：请直接查阅 [MVSplat 官方 GitHub 的 Installation 说明](https://github.com/donydchen/mvsplat#installation)。本项目不提供环境搭建步骤，安装过程以原仓库说明为准。

### 1.1 分支用途

本文以本地 main 当前代码为准。本次文档修改前，main 与 `full_shared` 的文件内容一致。

`baseline_depth_error` 是 RE10K 迁移到 nuScenes 的历史纯视觉基线分支；`baseline.yaml` 当前启用 target MSE + 0.05 LPIPS（第0步开始）。其余探索分支暂不纳入实验。

`baseline_depth_error` 与 main 不只相差新增 loss 和 LiDAR：main 在 Gaussian 构建前将相机 Z-depth 按偏移像素射线范数转换为射线距离，而`baseline_depth_error`分支直接传入深度。

> **正式消融统一入口**：

等你搭好环境和跑通评测时，我会把你加为这个项目的 contributor，修改可以 push 到 `full_shared` 分支上，`main` 分支用来保存可行版本，如果遇到错误可以回退。

看到 Markdown 中没有说清楚的地方可以直接在群里问，不要猜想。

### 1.2 动态区域与 LiDAR

| 环节 | `main/full_shared` 当前实现 |
| --- | --- |
| 动态 mask 来源 | 仅 context 的 nuScenes annotation 属性：`vehicle.moving`、`pedestrian.moving`、`cycle.with_rider` |
| mask 形状 | 3D 框投影后的2D矩形；每侧按对应宽/高的15%扩展，至少8像素 |
| RGB 与高斯 | 输入 RGB 完整保留，特征和 cost volume 全图计算；动态高斯不删除，两个 context 的完整高斯合并渲染 |
| target MSE / LPIPS | 全图计算，动态区域参与；LPIPS 权重0.05，从第0步启用 |
| context RGB | 完整高斯渲染回各 context 后，按各自静态 mask 计算 MSE，并按有效静态元素数归一化；权重1.0 |
| LiDAR 加载 | `load_lidar_depth=true` 时仅加载 context 对应单帧 `LIDAR_TOP`，投影为裁剪后分辨率的相机 Z-depth，同像素取最近点 |
| 动态 LiDAR | 原始点云仍需读取并投影；落在各自 context 动态框内的点，在写入深度图前丢弃，缺失/动态像素记0；训练和测试均执行 |
| D 深度监督 | 对 clamp 前、硬替换前的原始逆深度与有效 LiDAR 的1/Z做 Smooth L1；weight=1、beta=0.01；有效点须有限、正值且在 near/far 范围内 |
| B 硬替换 | 在预测深度 clamp 后、Gaussian 构建前，用有效 LiDAR Z-depth 直接替换；零值不替换，动态框内保留网络预测 |
| 测试指标 | 整图 PSNR/SSIM/LPIPS，不屏蔽动态区域 |

硬替换位置沿最终深度路径不再给视觉深度预测回传梯度，D 仍监督替换前的原始预测。context loss 只屏蔽误差位置，动态高斯若影响框外像素仍可能获得重建梯度。

测试仍使用 context 的动态标注进行 LiDAR 过滤，因此 test1 应注明“LiDAR + context 动态标注预处理”的输入条件。`load_lidar_depth=false` 时当前仍生成 context mask，但不读取点云。

## 2. 消融实验步骤

1. **检查代码**：确认逻辑是否有明显错误，可边做实验边检查。

2. **对齐实现**：记录 `full_shared` 与 `baseline_depth_error` 的历史差异。

3. **扩展数据**：将数据从 mini 扩大到 trainval，按数据提供方的访问流程和许可来。

4. **跑通测试**：数据集与环境准备完成后，按第4节修正评测划分，用已有 checkpoint 跑通非空测试，确认数据读取、模型推理、渲染及现有指标输出正常。

5. **优先补充深度指标**：测试跑通后、正式消融训练前，实现测试集全部有效 LiDAR 投影像素上的 AbsRel，并保存逐样本身份与指标。读取硬替换前的网络预测，明确 clamp 口径；bias 开启时后续仍执行硬替换，PSNR/SSIM/LPIPS 基于硬替换后的渲染结果计算。先用少量测试 batch 验证深度指标与渲染指标两条路径，具体口径见第6节。

6. **建立对照**：建立同预算纯视觉微调基线(关闭full_shared的新增 loss 和训练推理时的 LiDAR 硬替换)，再解释 LiDAR 监督、硬替换和 context 重建的贡献。

7. **记录指标**：正式实验统一报告 PSNR、LPIPS、SSIM、硬替换前深度的 AbsRel、推理时间和训练时间。所有测试组均计算 AbsRel，不受 D 或测试 bias 开关影响。

## 3. 历史结果

历史结果使用 mini、176×320。下表数值沿用既有记录，本次未重跑核验；旧 checkpoint 未采用当前动态 LiDAR 过滤方法。

### CAM_6

| 实验 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | steps |
| --- | ---: | ---: | ---: | ---: |
| `baseline_depth_error`，直接推理 | 20.0636 | 0.5540 | 0.3676 | 0 |
| baseline，直接推理 | 20.1596 | 0.5534 | 0.3652 | 0 |
| `full_shared` | 20.4492 | 0.5537 | 0.3213 | 40000（总训练 60000 步） |

CAM_6 表示六路相机样本共同训练：每个样本仍是同一相机 `[t-1,t+1] → t`，不是六相机联合融合。

## 4. 数据扩展与评测划分

### 4.1 从 mini 扩展到 trainval

准备完整 `v1.0-trainval` 元数据及对应 samples 等数据，沿用 nuScenes 根目录结构与 SDK。训练覆盖：

```yaml
dataset:
  root: datasets/nuscenes
  version: v1.0-trainval
```

保持六路相机、176×320、near=1、far=80、frame_stride=1、keyframe 设置、当前仅 context 的动态 mask 和裁剪方式不变，先不要同时改分辨率。记录实际场景数、每路有效窗口数、跳过的样本数、LiDAR 有效点比例。

### 4.2 正式实验前修正评测划分

`full_shared` 的 `src/dataset/dataset_nuscenes.py::_build_index` 当前行为：mini 的 val/test 都选 mini_val；非 mini 的 train/val/test 分别选官方 train/val/test。

> **评测前置条件**：只把 version 改为 trainval 后执行 mode=test，会选择官方 test 场景，可能得到空数据；不能将空评测视为通过。

官方 test 也不适合当前依赖动态 annotation 的本地评测流程。

目前设置 version=v1.0-trainval 后运行 mode=test，代码会找官方 test 场景。但 trainval 数据包含的是 train 和 val，因此应让本地 mode=test 使用官方 val 场景。使用官方 train 训练、官方 val 报告本地结果，**训练步数经预实验验证后统一确定，不根据最终报告集分数挑选**。按完整 scene 划分，整段视频只属于一个集合即可。

修复后先打印并核对场景列表、样本数和集合不相交，再用少量 batch 验证 train/离线 test。nuScenes 使用自己的时序采样逻辑，不要直接套用 RE10K 的 evaluation index JSON。

## 5. 第一轮必须完成：8组训练、16组评测

正式性能对照固定 `full_shared` 架构、全参数训练、相同 RE10K 初始化，各组独立训练，**正式训练步数尚未验证，需通过预实验检查收敛趋势、样本覆盖和算力预算后统一确定**。历史实验的步数不作为新实验预算依据。确认某项功能是否生效先按下列验证层级执行。三个训练因素做完整的二元组合：

- D：`lidar_inverse_depth` 有/无；有时 weight=1.0、beta=0.01。
- C：`context_rgb` 有/无；有时 weight=1.0。
- B_train：`model.encoder.use_lidar_bias_train` 为 true/false。

每个训练 checkpoint 分别以 `use_lidar_bias_test=false` 和 `true` 评测，共8次训练、16次评测/seed。测试开关不会改变已学权重，不需要为它再训练一遍。若开启在线验证，其结果会受 test 开关影响，因此本轮保持在线验证关闭、统一离线评测。

### 功能验证顺序

- **配置检查，不训练**：用 `--cfg job` 确认 loss 列表、训练/测试硬替换开关、数据版本及输出路径。
- **前向与数据检查，1～数个 batch**：确认 split 非空、数据形状正确；有效 LiDAR 像素在 bias 开启时被替换，关闭时保留视觉预测；无效点不替换。同一权重切换测试开关直接评测即可，不重训。
- **反向与开关检查，1～数个 optimizer step**：确认启用的 loss 参与总损失和预期参数梯度，删除的 loss 不再执行其专用路径。仅观察 loss 数值不足以证明梯度路径正确。
- **短程稳定性，按需几十至几百步**：检查 NaN、显存、数据循环及运行错误；必要时延长。这类实验标记为功能验证，不据此宣称最终质量提升或收敛结论。
- **正式消融，使用经预实验验证后统一确定的训练预算**：功能验证通过后再启动，用于 PSNR/SSIM/LPIPS 等最终性能对照。已有匹配条件的 checkpoint 可复用，不重复训练。

短程训练覆盖 `trainer.max_steps` 会改变 OneCycleLR 调度；其结果不能当作正式训练的等价片段。计时也可用独立短程运行完成，但必须满足预热和测量窗口要求；完整正式训练总时长仅从正式训练累计。

### 5.1 训练矩阵

基础 loss 统一保留全图 target MSE + 0.05 LPIPS，LPIPS 从第0步生效。当前 `baseline_depth_error` 的 `baseline.yaml` 已与此基础目标对齐，但旧结果不因此自动变成同目标的实验。不要把其他历史阶段的 `cross_visual_depth` 等目标混入。

| ID | D | C | B_train | B_test评测 | 定义 |
| --- | --- | --- | --- | --- | --- |
| E000 | 无 | 无 | false | false / true | 原 RGB loss 全参数训练 baseline；test=false 是纯视觉基线 |
| E100 | 有 | 无 | false | false / true | 仅增加 LiDAR 深度监督 |
| E010 | 无 | 有 | false | false / true | 仅增加 context RGB |
| E110 | 有 | 有 | false | false / true | 两个新增 loss，无训练硬替换 |
| E001 | 无 | 无 | true | false / true | 仅增加训练硬替换 |
| E101 | 有 | 无 | true | false / true | 深度监督 + 训练硬替换 |
| E011 | 无 | 有 | true | false / true | context RGB + 训练硬替换 |
| E111 | 有 | 有 | true | false / true | 完整训练方案；test=true 对应 `full_shared` |

ID 三位依次表示 D、C、B_train。报告结果时增加后缀 `_test0` / `_test1`。例如 E000_test1 是纯视觉训练后仅推理注入 LiDAR，不能命名为纯视觉测试。

另保留 RE10K 未微调直接推理 R0 作为参考，不计入8组训练，不能替代 E000 的场景适配训练基线。

建议先完成 E000/E111，再补齐其他6组；全部均为必做，不用逐项移除的少数组合替代完整矩阵。现有 mini 60000总步数训练中取出的40000步结果只作历史参考；新表统一使用经预实验确定的训练步数对应的 checkpoint，mini 与 trainval 分表。

### 5.2 每个 checkpoint 评测两次

对每组使用对应训练配置（包括相同的 loss 删除覆盖）及同一个按统一训练预算完成的 checkpoint。

训练开关在 eval 模式不生效，测试由 use_lidar_bias_test 决定。所有16组使用同一评测 split、窗口和指标。输出目录为 `test.output_path / wandb.name`；禁止覆盖旧结果。

### 5.3 需要回答的问题

- 基础微调收益：R0 对比 E000_test0。
- D贡献：固定 C、B_train、B_test，对比 D有/无的配对结果。
- C贡献：固定 D、B_train、B_test，对比 C有/无的配对结果。
- 训练硬替换贡献：固定 D、C、B_test，对比 B_train真/假。
- 测试硬替换贡献：同一个 checkpoint 的 test1 与 test0 配对。
- 训练/测试失配：比较 B_train/B_test 的 false/false、false/true、true/false、true/true，检查是否依赖训练时的锚点。
- 交互作用：检查 D或C的收益是否随训练硬替换改变，不能只用 E111 对比 E000 就归因于某一组件。

## 6. 统一训练与评测口径

- **训练条件统一**：训练步数经预实验确定，各组使用相同 batch size、学习率、seed、初始化和调度，独立训练，不从 E111 接着训练其他消融。统一 checkpoint 选择规则，测试集不参与选模。
- **指标统一**：所有测试组报告整图 PSNR/SSIM/LPIPS，以及全部有效 LiDAR 投影像素上的 AbsRel；有效点沿用动态过滤和 near/far 规则。
- **深度与渲染分别评估**：AbsRel 使用硬替换前的预测，并统一 clamp 口径；bias 开启时仍照常硬替换后渲染，计算 PSNR/SSIM/LPIPS。所有组计算 AbsRel 时均加载 LiDAR，bias 关闭时仅作为评测真值；纯视觉计时另行关闭 LiDAR 加载。
- **结果可追溯**：保存每个样本的场景、相机、窗口身份及指标，汇总逐相机、逐场景结果；固定相同样本展示 GT、各组结果与误差图。
- **补充验证**：预算允许时，为 E000/E111 和关键消融补充多 seed，报告均值与波动。

### 6.1 训练与推理时长：必测项

正式8组训练均记录训练耗时，16组测试均记录推理耗时，与质量指标一起交付。功能验证无需跑满正式训练预算；稳定阶段速度可独立短程测量，完整训练总时长随正式训练记录。

#### 训练耗时

- 记录完整正式训练的实际墙钟时间（小时），包括数据读取、前向、loss、反向、优化器更新和按统一频率保存 checkpoint。启动/数据索引/加载权重时间另外记录；恢复训练需累加各段实际运行时间，不含停机等待。
- 另测稳定阶段平均 ms/optimizer step、samples/s，以及峰值显存。建议前100步预热，随后至少计时500步；所有组使用相同区间、batch size、梯度累积和 checkpoint 频率。计时窗口是否包含保存 checkpoint 要注明。
- context loss 增加的 context 渲染属于训练代价，应纳入。关闭项从 loss 列表删除，不能仅设 weight=0 后将无效计算算作该组必要开销。

#### 推理耗时

- 模型时间：分别测 encoder（包含 Gaussian 构建）、decoder（渲染一个 target）及编码到渲染完成的总延迟，单位 ms/sample；batch size=1，一个 sample 为同相机两张 context 输入、一个 target 输出。
- 完整流程：另测包含图像读取、LiDAR 读取与投影、数据预处理、CPU→GPU传输和模型执行的耗时/吞吐，写清边界。单独列出一次性模型加载和数据索引构建时间。无需 LiDAR 的 test0 计时运行应关闭 LiDAR 加载；保留加载的统一数据质量评测结果不能当作纯视觉部署开销。
- 计时单独运行，关闭 PSNR/SSIM/LPIPS、保存图片和视频，不把评测器计算或磁盘输出算作模型推理。建议先预热20个样本，随后固定相同的至少200个窗口，重复3次，报告均值、中位数、P95和吞吐。
- 单目标场景的推理 FPS 可由稳定总推理时间换算，不能只用 decoder 时间宣称整套模型 FPS；也不能将六路独立样本吞吐解释成六相机同步重建 FPS。

#### 计时实现与环境

当前 `test.eval_time_skip_steps=5` 仅在 compute_scores=true 的分支中记录用于汇总的跳过数量，不控制模型预热；关闭指标后的专用计时必须自行预热。`benchmark.json`、`peak_memory.json` 在关闭指标时也会输出。当前没有训练总时长、分位数和端到端耗时的完整自动统计。

当前 `src/misc/benchmarker.py` 使用 CPU wall clock 包围 GPU调用，未显式同步 CUDA；现有 `benchmark.json` 仅作参考，不能直接认定为准确 GPU 时长。下一位同学需实现专用计时：模型阶段使用 CUDA Events 并在读取结果前同步；完整流程/训练窗口用 perf_counter，边界同步 CUDA。批量计时窗口避免每步强制同步扰动吞吐。阶段拆分计时与总吞吐可以分开测量。

固定 GPU型号/数量、CPU、精度、PyTorch/CUDA版本、分辨率、batch size、worker数和后台负载，计时不要与其他训练并行。数据缓存、是否含动态 mask 生成及 LiDAR 预处理必须注明。短程效率测量和正式训练实际总耗时分别报告，不用短程外推值冒充完整训练实测值。

| 训练组/seed | 训练总时长 h | 启动时间 s | 稳态 ms/step | samples/s | 峰值显存 GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 待填写 | | | | | |

| 组别/test开关 | encoder ms | decoder ms | 模型总延迟 ms（均值/中位/P95） | 完整流程 ms/sample | 流程吞吐 samples/s | 峰值显存 GiB |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| 待填写 | | | | | | |

## 7. 第二轮：主结论成立后再做

1. 深度权重：0.1/1/10，或 context 权重0.1/0.5/1。一次只改变一类权重；不是第一轮必做项。
2. 若发现硬替换使深度边缘或遮挡处变差，先量化失败，再考虑置信度融合或属性联合修正。不要为了创新堆模块。
3. 外部模型对比：以 **DepthSplat 迁移到自动驾驶场景**为重点，按第 7.1 节独立复现并进行场景适配训练；DrivingForward、ADGaussian 等方法可作为后续调研对象。明确相机数、LiDAR、已知位姿、动态标注和分辨率差异，不能直接抄不同协议的论文指标做排名。
4. 预算允许时在第二数据集或第二前馈骨干验证迁移；不作为启动第一轮的前置条件。

### 7.1 外部模型对比：DepthSplat 自动驾驶场景迁移

**目的**：将 DepthSplat 迁移到 nuScenes 自动驾驶场景，与本项目的 LiDAR 方案比较，回答在统一任务和训练预算下，LiDAR 信息与单目深度特征分支哪一种更有助于几何恢复和新视角渲染。实验前不预设哪一种更好。

**代码边界**：外部模型必须基于 DepthSplat 官方仓库独立实现和运行，**不能使用本仓库的代码**，包括模型、数据加载、训练、渲染和评测实现。所需 nuScenes 数据适配、训练入口及评测逻辑均在外部仓库中独立完成。可以共享原始数据、场景划分清单、样本清单和评测协议，以保证比较条件一致；记录外部仓库地址、commit、配置及独立修改内容。

**迁移后必须进行场景适配训练**：不能仅用原始预训练权重在 nuScenes 上直接推理，就据此判断单目深度特征分支的效果。先验证数据、相机参数、位姿、深度约定及渲染链路，再在相同 nuScenes 官方 train 场景上微调，并在统一官方 val 场景上评测。直接推理结果只作为迁移前参考，正式比较使用适配训练后的 checkpoint。主对比使用经预实验验证后确定的统一训练预算及相同有效 batch size，记录初始化来源、可训练参数、优化器和学习率调度；存在无法对齐的设置时需明确说明。

| 对照项 | 训练与测试条件 | 用途 |
| --- | --- | --- |
| 本项目 E000_test0 | 同预算场景适配训练；纯视觉输入 | 衡量本项目纯视觉基线 |
| DepthSplat 适配模型 | 独立官方实现；完成场景适配训练；保留其单目深度特征分支，训练与测试不使用 LiDAR | 衡量单目深度特征路线 |
| 本项目 LiDAR 方案 | 报告 E100_test0、E111_test0 和 E111_test1，注明训练监督、测试 LiDAR 及动态标注条件 | 区分 LiDAR 训练监督收益与推理输入收益 |

统一场景划分、相机与时序窗口、context/target 数量、分辨率、训练预算及指标定义，报告 PSNR/SSIM/LPIPS、独立深度误差、训练和推理耗时。单目深度模型的预训练数据与权重来源也须记录。E111_test1 使用额外测试传感器信息，其效果和部署代价应一起报告。

**结论边界**：跨模型比较同时包含骨干、预训练和训练目标差异，只能支持两种完整方案在该协议下的效果比较。若要进一步归因于“LiDAR 还是单目深度特征分支”，需在独立的 DepthSplat 仓库内增加受控对照：固定其他设置，分别比较原单目深度特征分支、移除该分支的视觉基线，以及以 LiDAR 信息替代该分支的适配方案；逐项说明 LiDAR 的注入位置、监督方式和测试输入。该组也不得复用本仓库代码。未完成受控对照时，不将跨模型分数差直接解释为某个分支更优。

### 7.2 可选：RGB 渲染 + 深度伪彩图对比（指标实验优先）

**优先级**：先完成第一轮 8 组训练、16 组评测，以及深度指标、训练/推理耗时和结果核对。有空再用已有 checkpoint 补这种论文定性图，不为出图额外训练、不占用指标实验或重跑的算力，也不作为第一轮完成的前置条件。原有固定 RGB 可视化照常交付，本节新增的深度导出和排版可后补。

**图是什么**：参考图中每种方法通常是一张目标视角 RGB 渲染图与同视角的深度伪彩图，并排展示外观和几何；准确的深度定义、归一化和颜色需以原论文图注为准。我们复现类似展示方式即可，不要求复现图中的 MuRF/EDUS，也不要为了凑面板新增外部方法训练。深度图不是把 RGB 套一个滤镜，需要模型输出深度或从重建的 Gaussian 渲染深度。

#### 建议对照与样本

- 优先使用 E000_test0、E100_test0、E111_test0、E111_test1；R0 或已完成独立适配评测的 DepthSplat 可在有空时补充。
- 从正式报告集固定 6～12 个窗口，覆盖道路、建筑、弱纹理、遮挡/薄结构，并保留失败案例。先固定样本清单，再批量导出各组，不按各方法分别挑最好的样本。
- 每组使用完全相同的 scene、camera、两个 context、target、裁剪、分辨率和目标相机参数。记录 seed、checkpoint、commit 和 bias 开关；E111_test1 标注“测试使用 LiDAR + context 动态标注过滤”。
- 主图建议列为 `Target GT RGB | 各方法 RGB + target rendered depth`，每行一个固定窗口；如果图太宽，像参考图一样每个方法排成一个 RGB/深度小面板。

#### 当前代码到哪里、还需要补什么

1. **现有入口只存 RGB**：`src/model/model_wrapper.py::test_step` 当前调用 decoder 时 `depth_mode=None`，`test.save_image=true` 只保存 `color/`；当前没有可直接开启的测试深度导出配置。不能仅改 YAML 就宣称已导出深度。
2. **目标视角深度**：在独立的可视化脚本或测试导出分支中，沿用已编码的完整合并 Gaussian 集合，将 target 的 extrinsics/intrinsics/near/far 传给 decoder，以 `depth_mode="depth"` 得到 `output.color` 和 `output.depth`；也可保留原 RGB 调用，额外调用 `decoder.render_depth(...)`。无需再次训练，也无需重复编码同一样本。
3. **渲染深度的口径**：`src/model/decoder/cuda_splatting.py::render_depth_cuda` 当前将 Gaussian 的相机 Z 当作颜色，用黑背景进行 alpha 合成，未按累计 alpha 归一化。它是渲染深度可视化，低透明度区域可能偏小，不等于前表面真值或网络原始预测。各自模型若采用不同深度渲染定义，需统一或在图注明确说明；不能直接据此新增定量排名。天空和低覆盖区域也不能仅靠颜色解释为几何准确。
4. **另存网络预测深度**：若要展示 LiDAR 对视觉深度学习的影响，另存各 context 的 `D_visual`（clamp 后、硬替换前）并与对应 context RGB 配对；需要补充导出这个中间量。不要把 context 预测深度贴到 target RGB 旁，也不要把硬替换后锚点当作网络预测改善。其原始逆深度来自 `raw_context_inverse_depth`，转换时按第 6 节统一 clamp 口径。
5. **导出内容**：保存未着色的 float32 深度 `.npy`、有效/覆盖 mask、RGB 与 GT PNG、深度伪彩 PNG，以及样本身份和色标参数 JSON。目标视角渲染深度和 context 原始预测分目录命名，避免混用；图内明确 `rendered depth` / `pre-anchor predicted depth`。

完成上述导出分支后，可沿用以下现有测试入口加载权重；**此命令本身仍只保证当前 RGB 导出，不会自动生成深度图**：

```bash
python -m src.main +experiment=full_shared mode=test \
  checkpointing.load=/absolute/path/to/matching_checkpoint.ckpt \
  model.encoder.use_lidar_bias_test=false \
  wandb.name=qualitative_test0 \
  test.compute_scores=false test.save_image=true test.save_video=false \
  test.output_path=outputs/qualitative \
  hydra.run.dir=outputs/qualitative_runs/test0
```

使用与对应实验组匹配的配置、loss 删除覆盖和已修正的报告 split；test1 改为 `use_lidar_bias_test=true`、保持 `dataset.load_lidar_depth=true`，并更换输出目录。最好在可视化脚本中按固定清单只跑选定窗口，避免为出几张图重跑整个数据集。此运行包含深度渲染和图片保存，不用于正式推理计时。

#### 色标、拼图与交付

- 所有方法、样本共用一种深度定义和固定色标。可采用相机 Z-depth 1～80 m，先计算 `u = clip((log(D) - log(1)) / (log(80) - log(1)), 0, 1)`，再使用 `turbo` 色图，并附颜色条及单位；若范围不适合目标渲染深度，可在全图组统一调整并记录。颜色方向一致，不对各方法分别拉伸。
- 可复用 `src/visualization/color_map.py::apply_color_map_to_image`。已有 `render_video_generic` 使用每次输出的分位数范围自动着色，不能原样用于跨方法公平对照；这里改用统一固定范围，并记录是否展示 depth、inverse depth 或 log-depth。
- 对 NaN/Inf、非正深度及明确判定的无覆盖像素单独置白或统一底色；不得把无效零值当近处深度。若额外渲染累计 alpha 并设覆盖阈值，各方法使用相同规则且记录阈值；当前 decoder 不直接输出覆盖 mask，需补实现，不能把天空一律假定为无效。
- RGB、深度和误差图保持相同尺寸/裁剪，禁止各方法分别平滑、美化。稀疏 LiDAR 叠加图可作为补充，缺测位置保持缺测，不包装成稠密 GT；深度误差只能在有独立有效参考的位置计算。
- 最终交付固定样本清单、原始深度/图片、统一色标配置、导出和拼图脚本、可复现命令，以及论文可用的 PNG/PDF。暂时没时间完成时在台账标记“可选出图未做”，优先保证定量实验完整。

## 8. 交付清单与记录模板

下列记录中，逐样本身份、独立深度误差、准确GPU计时和端到端/训练计时尚需补充实现，不能把要求当作现有输出。

### 8.1 每组交付材料

- [ ] **代码与配置**：git commit、完整 resolved config（含 `.hydra/config.yaml` 和 overrides）。
- [ ] **运行条件**：环境版本、启动命令、seed。
- [ ] **数据记录**：split 场景列表、样本数。
- [ ] **权重与日志**：初始化和最终 checkpoint 路径、训练日志。
- [ ] **评测与计时**：原始分数 JSON、训练/推理原始计时记录与统计脚本。
- [ ] **展示材料**：汇总表与固定可视化。

先确认历史 `full_shared` 40000 checkpoint 的实际路径，本文不虚构路径。

### 8.2 实验记录表

| ID/test开关/seed | commit | 数据/split | steps/调度 | checkpoint | PSNR | SSIM | LPIPS | 原始深度误差 | 输出目录 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 待填写 | | | | | | | | | |

### 8.3 第一轮需要回答的问题

1. 完整数据上，E111 是否优于 E000？
2. 收益主要来自哪一项？
3. 去掉测试 LiDAR 后还保留多少收益？
4. 六路相机是否一致？
5. 几何改善与渲染改善是否一致？

无法支持的结论如实保留。

## 9. 执行时间表

**截止目标：2026 年 11 月 29 日前完成全部消融实验与结果交付，11 月 30 日作为最终截止日。** 第一轮完整覆盖每个 seed 的 8 组训练、16 组评测；第二轮扩展消融安排在第一轮之后。以下按单 seed 主实验排期，多 seed 补充视实测算力安排，不替代任何必做组。

| 日期 | 工作安排 | 阶段交付与验收 |
| --- | --- | --- |
| 11 月 1—3 日 | 准备 trainval 数据及环境；修复本地 test 使用官方 val 的划分；核对各组配置与场景集合；用已有 checkpoint 跑通测试 | 数据可读、train/val 场景不相交、评测非空且推理与渲染正常；保存场景列表、样本数和 resolved config |
| 11 月 4—5 日 | 测试跑通后优先补充并验证硬替换前 AbsRel 与逐样本记录；随后完成前向、反向、短程稳定性检查及计时脚本 | 深度指标正常输出，bias 开启时仍硬替换后渲染并计算 PSNR/SSIM/LPIPS；各开关和梯度路径正确；动态 LiDAR 已过滤；得到实测 ms/step、显存；通过预实验确定统一训练步数并估算单组训练时长 |
| 11 月 6—10 日 | 优先按经验证的统一预算完成 E000、E111 训练，各自执行 test0/test1 评测；其余已验证配置可按资源提前启动 | 2 组训练、4 组评测；确认完整方案和纯视觉基线均能完成全流程 |
| 11 月 11—18 日 | 按统一预算完成 E100、E010、E110、E001、E101、E011 训练，并随完成进度执行双开关评测 | 累计完成全部 8 组训练、16 组评测；保存 checkpoint、日志和原始分数 |
| 11 月 19—21 日 | 完成训练/推理耗时统计、逐相机与逐场景汇总、深度误差和固定样本可视化 | 第一轮完整结果表；检查异常、缺失记录及配对关系，列出需要重跑的任务 |
| 11 月 22—25 日 | 进行第二轮扩展实验：安排 DepthSplat 场景适配与外部对比、深度/context 权重实验及关键对照多 seed 补充 | 第二轮单独成表；11 月 21 日前按实测预算锁定重训练组数，所有确认纳入的消融均须在截止前完成 |
| 11 月 26—28 日 | 预留失败重跑和补测；核对全部实验的训练步数、输入条件、指标与计时口径 | 消除缺项；完成所有纳入范围的消融训练与评测，不再新增实验组 |
| 11 月 29 日 | 整理结论、汇总表、可视化、复现命令和交付材料 | 完成第 8 节交付清单；全部消融实验结束 |
| 11 月 30 日 | 最终复核与交接 | 检查文件、路径和记录可访问；不安排新的长程训练 |

### 排期执行规则

- **11 月 5 日前核算算力**：用实测单组训练时长计算 8 组训练、16 组评测及扩展实验的总 GPU 小时，预留失败重跑时间。并行任务按可用 GPU 和显存安排，计时实验独占测量资源；资源不足时及时落实额外算力。
- **第一轮优先**：不得为赶时间单独缩短某组经验证后确定的统一训练预算、漏掉训练组合，或省略 test0/test1 中的一次评测。数据准备、脚本开发和结果整理可与已验证的训练任务交错推进。
- **深度定性图可后补**：第 7.2 节 RGB/深度伪彩对比仅在指标、耗时与必要重跑任务得到保障后安排，用已有 checkpoint 完成，不挤占定量实验排期。
- **扩展范围提前确定**：第 7 节中的权重重训练、多 seed、外部方法复现与第二数据集工作量差异较大；11 月 21 日前根据第一轮结果和剩余算力明确本月范围。未纳入的探索项登记为后续工作，不能标记为已完成。
- **每天更新实验台账**：记录组别、seed、运行状态、当前步数、预计完成时间、输出目录和失败原因。11 月 18 日检查第一轮是否全部完成，11 月 25 日冻结新增任务，最后几天用于补齐和复核。
