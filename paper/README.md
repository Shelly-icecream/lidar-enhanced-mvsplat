# 论文初稿

英文标题暂定 **Sparse LiDAR Anchoring for Feed-Forward Gaussian Reconstruction of Driving Scenes**。这是可继续填实验的论文初稿，基于当前仓库 `full_shared` 的实际实现，不代表已验证性能结论。

- `main.tex`：完整正文，包含 Abstract、Introduction、Related Work、Method、Experiments、Conclusion 和自动生成的 References。
- `references.bib`：13 篇参考文献，正文均有引用；排除 InfiniSplat 和 4D 重建文献。
- `\result`：结果表中的空白单元格。
- `\blank`：作者信息、尚未确定的实验设置、数值差异等行内空白。
- 架构图和定性结果图目前为能直接编译的占位框，无需外部图片。

## 编译

在 Overleaf 新建空项目，上传 `main.tex` 和 `references.bib`，设置 `main.tex` 为主文件，使用 pdfLaTeX 编译。当前为通用双栏 article 模板，未绑定投稿会议；确定目标会议后再迁移模板。

本地安装 TeX 后，在 `paper` 目录执行：

```bash
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

当前环境已安装 TeX Live，并已完成 BibTeX + 两轮 pdfLaTeX 编译，生成 8 页 `main.pdf`，最终日志无未定义引用或交叉引用警告。正文、引用键和环境配对也已通过静态检查；版面仍需后续排版调整。

VS Code 的 LaTeX Workshop 已配置 `latexmk (PDF + bibliography)` 为默认构建方案，会自动处理参考文献与所需的多轮编译。也可在 `paper` 目录执行 `latexmk -pdf main.tex`。只运行一轮 pdfLaTeX 时，引用可能显示为 `[?]`；这通常需要 BibTeX 和后续编译，并非缺少字体。

## 方法口径

正文以项目 README、HANDOFF_ABLATIONS 和代码为依据：

1. 同相机两个时序 context 输入，共享完整 backbone 和 head；六路相机样本共同训练不写成六相机联合融合。
2. LiDAR 监督 raw inverse depth，位于 clamp 和硬替换之前；有效点使用 Smooth L1，beta=0.01。
3. LiDAR 硬替换在深度 refinement 后、Gaussian 构建前；训练和测试开关分别处理。
4. Gaussian subpixel ray 的 Z-depth 到 ray-distance 转换是正确几何约定，所有消融统一使用，不包装成新网络模块。
5. 完整合并 Gaussian 集合渲染各 context，只在各自静态区域计算 context MSE；target MSE/LPIPS 及图像指标使用全图。
6. context 动态框过滤属于静态重建的预处理，不宣称具备 4D 动态建模能力。测试 LiDAR 过滤依赖 context annotation，需要明确披露。
7. 原 adapter 的 Gaussian 尺度依赖深度，所以硬替换不只影响中心坐标；文中已说明。

## 实验待补

不使用交接文档中的历史 mini 数值填正式结果。当前正文没有“超过 SOTA”“显著提升”“实时”等尚无当前实验支撑的结论。

- 修正完整 trainval 本地测试的 split 映射并核对非空样本、scene 不交叉；本文描述的是修正后的计划协议，并未修改数据代码。
- 确定训练预算、选模规则、development 子集、随机种子、硬件、精度和软件环境。当前配置的 60000 步不自动作为正式实验预算。
- 完成 8 组独立训练 × 两个测试 anchoring 开关，即每 seed 16 组评测。
- 补齐原始预测深度 AbsRel、逐样本身份记录、准确 CUDA 计时、端到端与训练耗时；当前要求不等于代码已有这些输出。
- 当前 AbsRel 协议是每样本在有效 context LiDAR 像素上平均，再对非空样本平均。主表深度误差使用 clamp 后、硬替换前预测；同 checkpoint 的 test0/test1 深度值应一致。
- 若要证明对未输入测点的泛化，另做固定 LiDAR holdout；它是建议扩展，未写成已完成实验。
- 模型对比仅包含 MVSplat 和 DepthSplat，另保留本方法组件消融。DepthSplat 需要独立适配、训练、评测；空白结果行不代表复现已完成。DrivingForward、EVolSplat、ADGaussian 等只作为相关工作引用，不安排实验对比。输入条件不同需分组解释。
- 完成实验后改写 Abstract 末尾、结果分析和 Conclusion，加入由数据支撑的发现；图表中补充多 seed 波动及逐场景分析。

## 引用核对（2026-11-05）

保留可追溯来源链接，预印本不推断为顶会录用。

| 工作 | 初稿采用状态 | 核对来源 |
| --- | --- | --- |
| MVSplat | ECCV 2024 | [作者官方仓库](https://github.com/donydchen/mvsplat)、[论文](https://arxiv.org/abs/2403.14627) |
| DepthSplat | CVPR 2025 | [正式论文集](https://openaccess.thecvf.com/content/CVPR2025/html/Xu_DepthSplat_Connecting_Gaussian_Splatting_and_Depth_CVPR_2025_paper.html) |
| DrivingForward | AAAI 2025 | [正式出版页面](https://ojs.aaai.org/index.php/AAAI/article/view/32793) |
| EVolSplat | CVPR 2025 | [CVF 正式论文](https://openaccess.thecvf.com/content/CVPR2025/papers/Miao_EVolSplat_Efficient_Volume-based_Gaussian_Splatting_for_Urban_View_Synthesis_CVPR_2025_paper.pdf)、[作者论文页](https://arxiv.org/abs/2503.20168) |
| ADGaussian | 作者在 v2 注明 ICRA 2026 录用 | [最新论文页](https://arxiv.org/abs/2504.00437)；采用更新标题 **via Multi-modal Joint Learning**，不再沿用早期 **with Multi-modal Inputs** |
| GeoForward | arXiv 2026 | [论文](https://arxiv.org/abs/2610.23895)；正文只讨论几何引导与静态重建相关部分 |
| SpectralSplat | arXiv 2026 | [论文](https://arxiv.org/abs/2604.03462)；不与近名跟踪工作混淆 |
| VR-Drive | NeurIPS 2025 主会 | [正式论文集](https://proceedings.neurips.cc/paper_files/paper/2025/hash/a6ab94e907d24814e3a3ceda39a2ec64-Abstract-Conference.html) |

另含 3DGS、pixelSplat、nuScenes、LPIPS 和 SSIM 的基础引用，来源链接见 `.bib`。预印本提交前建议再次核实版本和正式出版信息。
