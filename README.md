# 算子学习 PDE 数据集

用数值求解器生成一维和二维偏微分方程的输入场与解场。项目提供独立的 Python 求解器、统一的 HDF5 格式和按样本划分的训练、验证、测试集。空间域为单位区间或单位正方形。

## 方程、边界和数值方法

| 数据集 | 方程 | 算子输入 → 输出 | 边界条件与数值方法 |
| --- | --- | --- | --- |
| `poisson1d` | $-u_{xx}=f$ | 源项 → 稳态解 | 齐次 Dirichlet，二阶中心差分与带状线性求解 |
| `heat1d` | $u_t=\kappa u_{xx}$ | 初值、扩散系数 → 解轨迹 | 周期，Fourier 谱离散与逐模态精确时间推进 |
| `burgers1d` | $u_t+\partial_x(u^2/2)=\nu u_{xx}$ | 初始单元平均值、黏性系数 → 单元平均值轨迹 | 周期，守恒有限体积、Rusanov 通量、中心黏性通量、SSP RK2 与 CFL 子步 |
| `darcy2d` | $-\nabla\cdot(a\nabla u)=f$ | 渗透率场、源项 → 稳态解 | 齐次 Dirichlet，面系数调和平均的五点通量离散与稀疏直接求解 |
| `reaction_diffusion2d` | $u_t=D\Delta u+r u(1-u)$ | 初值、扩散系数、反应率 → 解轨迹 | 双向周期，Strang 分裂、FFT 推进离散 Laplacian、精确 logistic 反应子步 |

## 快速开始

需要 Python 3.10 或更高版本。在仓库根目录运行：

```shell
python -m pip install -e ".[dev]"
pde-data list
pde-data generate burgers1d --samples 128 --nx 128 --t-final 0.5 --snapshots 21 --seed 42 --output data/burgers1d.h5
pde-data generate darcy2d --samples 128 --nx 64 --ny 48 --seed 42 --output data/darcy2d.h5
pde-data inspect data/darcy2d.h5
python -m pytest -q
```

也可用 `python -m operator_pde` 运行相同命令。重复运行时请指定新的输出路径。程序逐样本写入压缩 HDF5，写完后发布完整文件。Python 接口可在脚本里直接使用：

```python
from operator_pde.dataset import DatasetConfig, generate_dataset

config = DatasetConfig(equation="heat1d", samples=128, nx=128, seed=42)
generate_dataset(config, "data/heat1d.h5")
```

## 数据与训练

| HDF5 路径 | 含义 |
| --- | --- |
| `inputs` | `(N, C, X)` 或 `(N, C, Y, X)`。每个标量系数扩展为一个空间常数通道。 |
| `targets` | 稳态为 `(N, 1, *空间形状)`，时变为 `(N, T, 1, *空间形状)`。输出场通道为 `u`，轨迹第一个快照是初值。 |
| `grid/x`、`grid/y`、`grid/t` | 一维坐标数组，`y` 和 `t` 按方程类型提供。二维空间顺序为 `(y, x)`。 |
| `splits/train`、`splits/val`、`splits/test` | 三组互斥的零基样本索引，覆盖所有样本。默认比例约为 80%、10%、10%，每组至少一个样本。 |

文件属性记录输入通道顺序、数组轴顺序、边界类型、网格布点、生成参数和格式版本。周期网格的最后一点小于 1。Burgers 的周期单元以 `grid/x` 为中心，第一个单元跨越周期接缝。零 Dirichlet 网格含两个端点，二维 Darcy 含四条边界。

```python
import h5py

with h5py.File("data/burgers1d.h5", "r") as data:
    batch_ids = data["splits/train"][:16]
    initial_and_parameters = data["inputs"][batch_ids]
    next_snapshots = data["targets"][batch_ids, 1:]
```

可用稳态输入预测整个解场，也可用时变输入预测整个轨迹或指定时刻。按轨迹保留原有样本划分，在训练集上估计归一化统计量。固定生成参数、种子和软件环境即可重现样本和划分。

## 采样与精度

- Poisson 使用随机低频正弦源项。Darcy 使用独立随机低频场生成正渗透率和源项。
- 热方程和 Burgers 使用随机周期 Fourier 初值，分别均匀采样 $\kappa\in[0.005,0.05]$、$\nu\in[0.001,0.02]$。
- 反应扩散使用经 logistic 函数映射的随机周期初值，均匀采样 $D\in[0.001,0.02]$ 和 $r\in[0.5,3]$。

默认网格用于快速生成样本。标签精度由离散方法与分辨率决定。对低黏性 Burgers 的陡峭过渡层，生成基准标签前应检查加密网格下的解。测试覆盖解析模态、制造解、网格加密、守恒、解的取值范围，以及数据格式与划分的可复现性。
