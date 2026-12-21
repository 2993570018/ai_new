# 题 1　锂离子电池荷电状态估计及跨电池验证

本项目复现 4 只 NASA 电池的放电实验。它从原始测量列重新构造参考 SOC，训练线性回归、随机森林及两种 BP 网络，比较额定容量安时积分和混合估计。所有训练均在 CPU 上完成。压缩包附四份输入 CSV、基准结果和图件，安装好依赖即可离线计算。

## 1　快速运行

先完整解压源码包，进入含本 README 的文件夹。Windows 可以在该文件夹打开 Anaconda Prompt 或 PowerShell。若用 Anaconda，推荐新建环境，避免改动已有的科研环境。

```bash
conda create -n soc_course python=3.12 -y
conda activate soc_course
python -m pip install -r requirements.txt
python verify.py
python experiment.py
python verify.py --out results --compare
```

已有独立的 Python 3.12 环境时，从安装依赖这一行开始。也可以用 Python 3.12 自带的 venv。安装依赖通常需要联网。实验不需要 GPU、MATLAB、PyTorch、API 密钥或额外下载数据。

- `python verify.py` 核验随包的原始文件、分集、标签、训练集统计量、前缀一致性、混合递推、各项误差和阈值表。此步不训练模型。
- `python experiment.py` 重新训练、预测、分析并画图。输出在 `results/`，不会改动 `reference/`。进度按种子打印，第一次导入和字体缓存可能需要时间。
- `python verify.py --out results --compare` 先独立复算指标，再把本次结果与基准比较。全部通过时终端显示 PASS。绝对和相对容差均为 1e-5，排除硬件耗时。跨平台的数学库和浮点舍入可能改变最佳轮次，请保留两份结果以便检查。
- 再次执行会更新同一输出文件夹。想保留上次实验时可另指定 `python experiment.py --out run2`，对应核验命令为 `python verify.py --out run2 --compare`。请勿将自定义输出目录设为存放基准的文件夹。

### 运行环境

实测环境为 Linux x86_64、AMD EPYC 9V74、Python 3.12.16。NumPy 2.3.5、SciPy 1.17.0、pandas 2.2.3、scikit-learn 1.8.0、Matplotlib 3.10.8、threadpoolctl 3.6.0 和 joblib 1.5.3 见 requirements.txt。计算设为单线程。主实验种子为 42，稳定性实验另用 123、2024、7、21。两次同环境完整训练得到相同数值结果。计时随设备与系统负载变化。

## 2　从哪里开始阅读

| 文件 | 作用 |
| --- | --- |
| `数据说明.txt` | 原始发布方、实际镜像、固定版本、子集、字段、阈值和文件校验值 |
| `data/` | 四个逐点 CSV，保留镜像原始字节。不要用表格软件另存覆盖 |
| `prepare.py` | 读取校验、带载筛选、不等步长梯形积分、因果特征、按循环分集 |
| `experiment.py` | 模型训练、早停、时间常数选择、单线程计时、灵敏度与五次重复 |
| `diagnostics.py` | 首次过阈时间、按循环顺序四等分和最差点追溯，仅读测试预测 |
| `plots.py` | 重画正文四幅图、验证轨迹及四只电池的代表循环 |
| `verify.py` | 物理单位小例子、数据与模型输出核验、复现对照 |
| `reference/` | 论文采用的基准数据表、压缩逐点预测、统计结果和高清 PNG |
| `实验讲解与自查.md` | 公式、代码和典型测试循环的对应关系 |

## 3　单独运行某一步

```bash
python prepare.py
python prepare.py --export
python experiment.py --no-plots
python diagnostics.py --out results
python plots.py --out results
```

第一个命令打印数据划分。第二个命令另导出 `prepared/samples.csv.gz` 和 `prepared/cycles.csv`。第三个命令重新训练但不画图。后两条命令可以在已有结果上单独重算时间差或重新画图。若只想根据随附基准重画，先复制 reference 为 review，再运行 `python plots.py --out review`。绘图使用无界面后端，缺少中文字体时自动用英文轴名。

如果某个输入 CSV 缺失，执行 `python prepare.py --download`，程序只从固定版本补齐缺项并验证文件摘要。若网络不可用，直接从原压缩包恢复四个 CSV。程序不会静默使用其他数据。

## 4　论文和结果文件的对应关系

| 论文项目 | 在 reference 或本次 results 中查看 |
| --- | --- |
| 图1、表1 | `cycles.csv`、`split.csv` |
| 公式（1）至（3） | `prepare.py` 中的 increment、load_all、features |
| 公式（4）至（6） | `experiment.py` 中的 count 和 tune |
| 标准化、停止轮次、融合参数 | `scalers.csv`、`learning.csv`、`selected.csv`、`tau_grid.csv` |
| 图2、表2 | `predictions.csv.gz`、`metrics.csv`、`costs.csv` |
| 图3、表3 | `soc_bands.csv`、`metrics.csv` |
| 图4、表4 | `per_cycle.csv`、`threshold_cycles.csv`、`threshold_summary.csv`、`cycle_diagnostics.csv` |
| 表5 | `repeat_metrics.csv`、`repeat_summary.csv`，标准差为样本标准差 |
| 表6 | `sensitivity.csv`，只对估计端分别施加初值或电流偏差 |
| 图片及环境 | `figures/`、`environment.json` |

### 指标和模型代号

- `split=B0005` 仅指该电池的 135～168 次测试循环。训练、验证分别用 train 和 val 表示。另三只电池没有参与训练、标准化拟合或调参。
- `CC` 为起始值 100%、容量 2 Ah 的积分对照。`LR` 和 `RF` 分别为线性回归、随机森林。`BP` 直接使用电压、电流、温度。`BP_rel` 对应论文 BP-R。它使用电压、相对压降、相对温升和过去最多五个间隔的电压下降速率。`Hybrid` 用 BP-R 校正积分预测。
- 主表、代表循环和扰动试验用种子 42。表5汇总全部五个种子。MAE、RMSE、MaxAE、bias 的单位为百分点，R2 是无量纲决定系数。bias 为估计减参考后的算术平均。训练时间为秒，推理时间为每千个采样点的毫秒数。
- `predictions.csv.gz` 有 133254 条测试记录，列为电池、放电序号、带载时间、参考值及六列预测。可直接用 `pandas.read_csv("reference/predictions.csv.gz")` 读取。时间 t_s 以秒计，参考值和各预测均为 0 到 100 的数值。
- 全程指标按采样点等权，图4和阈值统计每个放电循环分别计算。四个测试集共 502 次放电，其中外部测试为 468 次。无过阈事件记为缺失，不能当作零时间差。
- 各表与摘要从未四舍五入的结果分别取位。不同位数之间请勿二次舍入。

## 5　使用范围

输入为公开数据的 CSV 镜像。下载位置和原作者见数据说明。脚本和研究参考稿在 AI 辅助下完成，具体范围见论文附录。课程要求独立完成并能讲解全部代码。建议先重跑，再按自查文件核对目标定义、盲测边界以及失效案例。
