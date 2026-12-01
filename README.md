# Project 2 · Iris 分类器可视化

仓库：[Rhy-hero/python-project2](https://github.com/Rhy-hero/python-project2) · [实验报告 PDF](report/project2_report.pdf)

完成课程 Project 2 的四项任务：二维分类区域与类别概率、三维决策平面、三维概率探针，以及保存状态的学习动画。`main.py` 保持教师版本不变，`tasks.py` 补全绘图，`extension.py` 实现扩展和评估。报告以深圳大学实验报告模板为基础。

## 快速运行

推荐 Python 3.12；在本目录执行：

```bash
python -m venv .venv
# Windows PowerShell：.venv\Scripts\Activate.ps1
# macOS / Linux：source .venv/bin/activate
python -m pip install -r requirements.txt
python run_all.py
python -m unittest discover -s tests -v
```

`run_all.py` 依次调用 `python main.py --completed` 和 `python extension.py`，生成全部必做图片、扩展 GIF、准确率记录及逐样本预测。使用 Matplotlib Agg，无须图形桌面、GPU、网络下载数据或 ffmpeg。Iris 随 scikit-learn 提供。动画生成可能需要约一分钟，具体取决于机器。

如需严格复现实验的软件版本，可用 `python -m pip install -r requirements-lock.txt` 替代通用依赖安装命令。验证环境：Python 3.12.14、NumPy 2.3.5、Matplotlib 3.10.8、scikit-learn 1.8.0、Pillow 12.3.0。`requirements-lock.txt` 另固定 SciPy、joblib 和 threadpoolctl。

单独运行或修改输出目录：

```bash
python main.py --completed
python extension.py
python run_all.py --out outputs_new
# 仅预览静态扩展图（正式提交应运行上面不带此选项的命令）：
python extension.py --skip-gif
```

## 任务与文件

| 作业要求 | 实现 | 输出（outputs/） |
| --- | --- | --- |
| Task 1 分类区域 | `tasks.py::plot_regions` | `logistic_regions.png`、`forest_regions.png` |
| Task 1 各类别概率 | `tasks.py::plot_probabilities` | `logistic_probabilities.png`、`forest_probabilities.png` |
| Task 2 三维边界 | `tasks.py::plot_boundary_3d` | `boundary_3d.png` |
| Task 3 三维概率 | `tasks.py::plot_probability_3d` | `probability_3d.png` |
| Task 4 学习过程回放 | `tasks.py::draw_frame`、`extension.py` | `learning_replay.gif`、`learning_snapshots.png`、`learning_accuracy.png` |
| 比较与核查 | `extension.py` | `classifier_comparison.png`、`probability_comparison.png`、`metrics.json`、`validation_predictions.csv` |

![分类器比较](outputs/classifier_comparison.png)

![学习过程回放](outputs/learning_replay.gif)

## 实验设置与真实结果

二维使用花瓣长、花瓣宽（cm）；150 个样本按 `random_state=42` 分层划分为 105 个训练样本和 45 个验证样本。StandardScaler **只拟合训练集**；验证集、19,200 个探针和保存状态输入复用同一个 scaler。两模型的划分、坐标范围及网格完全一致。

| 模型 | 训练准确率 | 验证答对数 | 验证准确率 |
| --- | ---: | ---: | ---: |
| LogisticRegression | 98.10% | 41/45 | 91.11% |
| RandomForestClassifier（100 棵树） | 99.05% | 43/45 | 95.56% |

混淆矩阵行是真实类别，列是预测类别，顺序均为 setosa、versicolor、virginica：

```text
Logistic: [[15, 0, 0], [0, 14, 1], [0, 3, 12]]
Forest:   [[15, 0, 0], [0, 14, 1], [0, 1, 14]]
```

蓝、橙、紫分别代表三种花；浅色背景代表预测类别。比较图深色空圈是验证样本，红叉是验证错分。所有概率图使用 viridis 和固定 0–1 色标；概率列按 `classes_` 对应物种。提供的 main.py 中三分类类序恰为 `[0,1,2]`。三维二分类类序为 `[1,2]`，virginica 使用列 1。

三维输入顺序为萼片宽、花瓣长、花瓣宽（cm），使用全部 100 个非 setosa 样本拟合。平面是 `w·x+b=0`，其 virginica 概率为 0.5。图展示已拟合模型的几何，**未做独立三维验证集评估**。概率图的 1,815 个淡色点是合成探针，彩色空圈才是观测花朵。

二维为保留教师指定范围，纵轴包含少量负宽度。负值无物理意义，远离观测数据的网格属于外推，不作为实际花朵的可靠预测。概率也没有经过校准；本次单一划分下高 2/45 的准确率不能证明随机森林普遍优于逻辑回归。

## Task 4 扩展：学习边界如何随状态变化

直接读取教师的 `data/learning_states.npz`，用标准化网格计算 `argmax(Z @ W + b)`；没有重新训练这些状态。全部 301 个状态的训练、验证准确率逐项重算并与 CSV 核对，绝对误差容限 `1e-12`。GIF 每 5 个 epoch 取一帧，共 61 帧、8 fps；右侧游标与当前状态同步。静态图另保存 epoch 0、15、300。

| epoch | 训练准确率 | 验证准确率 |
| ---: | ---: | ---: |
| 0 | 26.67% | 26.67% |
| 15 | 70.48% | 68.89% |
| 300 | 97.14% | 91.11% |

边界逐步接近数据簇，但训练准确率与验证准确率并非同步、单调上升。保存状态的线性模型与 scikit-learn 的 LogisticRegression 是两个来源，不能因末期验证率相同就认为权重一致。

## 报告与 Overleaf

`report/main.tex` 是主文件，`report/metadata.tex` 集中保存姓名、学号、学院、专业、教师、日期和仓库地址。未知个人信息保留空白，提交前填写；仓库地址已填好。

1. 将 `report/` 内的源码与 `figures/` 压缩上传为 Overleaf 项目（或使用之前提供的独立 Overleaf ZIP），选择 **XeLaTeX**，主文件选 `main.tex`。
2. 修改 `metadata.tex`，填写个人信息。当前源码已包含本仓库链接。
3. 编译两次并下载 PDF。当前报告为封面 1 页、正文 4 页；含红色贡献标注和真实运行图。

代码目录也自带完整 `report/`。结果重跑后，执行 `python prepare_report.py` 同步图片和数值，再在 report 目录用 XeLaTeX 编译两次。

```bash
python prepare_report.py
cd report
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
```

## GitHub 与提交

本仓库包括完整源代码、必要的小型状态数据、结果、报告源码/PDF、依赖和说明，不含虚拟环境与缓存。可通过绿色 Code 按钮下载 ZIP 或使用 Git 克隆。课程原始讲义 PDF 保留在教师压缩包，无需放到公共仓库。

交作业时提交：最终报告 PDF、GitHub 仓库链接；如课程平台还要求附件，再提交代码包。六张必做图和 Task 4 的 GIF 已随代码包提供。详见 `SUBMISSION.md`。

## 实现来源与检查

教师提供：`main.py`、`requirements.txt`、`data/`、任务说明；原始 README 的本地副本是 `README_assignment.md`（讲义链接指向教师原始 ZIP 内的 task-sources）。本次补全：`tasks.py`、扩展、指标导出、测试、复现说明及报告，使用 AI 辅助实现和整理；提交者应阅读理解并根据课程政策确认署名。未把教师管线或预存权重声称为个人训练成果。

6 项自动测试检查：训练集标准化、边界概率和范围、零系数处理、物种概率列映射、共享色标、所有保存状态与历史记录；实际运行结果见 `tests/test_results.txt` 和 `outputs/run_log.txt`。

报告模板来源：[ChaoFan996/Experiment-Report-Template-SZU](https://github.com/ChaoFan996/Experiment-Report-Template-SZU)，作者 Chao Fan、Kewei Ou，README 还署有 Ting Shu 更新。保留封面结构并压缩为适合作业的正文布局。更多来源见 `THIRD_PARTY_NOTICES.md`。
