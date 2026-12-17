# AlgoEng 中文指南

AlgoEng 研究大模型编程智能体能否进一步加速已发表算法论文中的高水平实现。比较对象是每道题指定的代码版本、构建方式和输入集合。结论的适用范围受这些条件限制。部分任务替换了原实现依赖的求解器，详见外部任务目录和实验数据说明。

## 仓库分工

| 位置 | 内容 |
| --- | --- |
| GitHub | 通用运行器、模型配置、评分、复算代码、测试和文档 |
| [Hugging Face 任务集](https://huggingface.co/datasets/GalenChen430/AlgoEng) | 51 道正式题、1 道合成测试题、题面、环境、生成器、判题器、输入、答案和元数据 |
| [Hugging Face 结果集](https://huggingface.co/datasets/GalenChen430/AlgoEng-Results) | 论文复算所需的 18 个 CSV 文件，以及 1,224 次尝试的最终提交源码 |
| 本地 PDF 目录 | 从有权使用的来源获得的论文原文，按 `<task_id>.pdf` 命名 |

任务集已公开，`archives/` 只存放 51 道正式题，`smoke/` 单独存放合成测试题。复算论文只需结果集的 18 个 CSV 文件和 `manifest.json`，无需下载源码包。以下命令在仓库根目录运行。`TASKS_DIR` 和 `RESULTS_DIR` 各自指向包含 `manifest.json` 的本地数据集根目录。解包、日志和计算输出默认写入被 Git 忽略的 `.algoeng/`。

## 先检查安装

```bash
python3 -m unittest discover -s tests
python3 -m algoeng --help
```

这两条命令只需要 Python 3.11 及以上版本。测试用临时构造的数据，不调用模型，也不启动 Docker。

## 复算论文

直接从 Hugging Face 复算可参考[下载命令](datasets.md#hugging-face)。已有本地结果集时，在仓库根目录运行以下命令。

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements/analysis.txt
python -m algoeng reproduce --source "$RESULTS_DIR"
```

主表在 `.algoeng/analysis/tables/main_results.tex`，区间估计在 `.algoeng/analysis/data/analysis/intervals.csv`。重复执行时用 `--out` 指定新目录。详见[统计说明](../analysis/README.md)。这里复用已归档的测量和评审标注，整个过程无需访问 API。

## 准备任务和运行新实验

```bash
python3 -m algoeng list --source "$TASKS_DIR"
python3 -m algoeng prepare smoke_001 --source "$TASKS_DIR" --tasks-dir .algoeng/smoke
python3 -m algoeng verify smoke_001 --source "$TASKS_DIR" --tasks-dir .algoeng/smoke
```

正式任务还需提供 `--papers-dir "$PAPERS_DIR"`。仅查看题目、生成器和判题代码时，可加 `--without-papers --tasks-dir .algoeng/inspect`。从 Hugging Face 下载时，安装 `requirements/hub.txt` 中的依赖，设置 `TASKS_REPO=GalenChen430/AlgoEng`，将任务集的完整 40 位提交哈希赋给 `TASKS_SHA`。把 `--source "$TASKS_DIR"` 替换为 `--repo-id "$TASKS_REPO" --revision "$TASKS_SHA"`，详见[下载示例](datasets.md#hugging-face)。

运行器要求 Linux x86-64、Python 3.12、Docker 和 Compose。按[运行指南](running.md)依次完成环境检查、合成任务测试、模型配置和正式运行。默认一次执行一个任务，只绑定本次运行的进程和容器。无需修改主机全局 CPU 配置。真实模型运行会产生费用。

## 计分

同一输入上先运行基线，再运行候选实现，逐轮计算基线用时除以候选用时的比值。取多轮比值的中位数，再对所有输入取几何平均。失败尝试记为零。论文总分将每次尝试的加速比下限设为一，再计算几何平均，表示失败或变慢时保留基线。

“每个输入都达到两倍，且可重复”要求同一任务的三次独立尝试中至少两次各自满足所有输入都达到两倍。不能把不同尝试的最快结果拼起来。
