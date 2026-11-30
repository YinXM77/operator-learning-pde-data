# 算子学习 PDE 数据集

用数值求解器生成一维和二维偏微分方程的输入场与解场。项目提供独立的 Python 求解器、统一的 HDF5 格式和按样本划分的训练、验证、测试集。空间域为单位区间或单位正方形。

## 快速开始

需要 Python 3.10 或更高版本。在仓库根目录运行以下命令，生成一份一维波动数据集和一份二维 Allen–Cahn 数据集。

```shell
python -m pip install -e ".[dev]"
pde-data list
pde-data generate wave1d --output data/wave.h5
pde-data generate allen_cahn2d --output data/allen_cahn.h5
pde-data inspect data/allen_cahn.h5
python -m pytest -q
```

也可用 `python -m operator_pde` 运行相同命令。用 `pde-data generate --help` 查看分辨率、样本数和随机种子等参数。程序逐样本写入压缩 HDF5，写完后发布完整文件。重复运行时请指定新的输出路径。

```python
from operator_pde.dataset import DatasetConfig, generate_dataset

config = DatasetConfig(
    equation="poisson2d", samples=128, nx=64, ny=48, seed=42
)
generate_dataset(config, "data/poisson2d.h5")
```

## 方程、边界和数值方法

### 一维

- `poisson1d` **Poisson** · `−∂ₓₓu = f`  
  源项 → 稳态解。齐次 Dirichlet 边界，二阶中心差分与带状线性求解。
- `heat1d` **热方程** · `∂ₜu = κ∂ₓₓu`  
  初值、扩散系数 → 解轨迹。周期边界，Fourier 谱离散与逐模态精确时间推进。
- `burgers1d` **黏性 Burgers** · `∂ₜu + ∂ₓ(u²/2) = ν∂ₓₓu`  
  初始单元平均值、黏性系数 → 单元平均值轨迹。周期边界，Rusanov 通量、中心黏性通量和 SSP RK2。
- `advection1d` **线性平流** · `∂ₜu + c∂ₓu = 0`  
  初始单元平均值、有符号流速 → 单元平均值轨迹。周期边界，MUSCL/minmod 限制重构、迎风通量和 SSP RK2。
- `wave1d` **波动方程** · `∂ₜₜu = c²∂ₓₓu`  
  初始位移、初始速度场、波速 → 位移轨迹。周期边界，Fourier 模态推进，保留平均初速度引起的零模态漂移。

### 二维

- `poisson2d` **Poisson** · `−Δu = f`  
  源项 → 稳态解。齐次 Dirichlet 边界，二阶五点差分与 I 型离散正弦变换（DST-I）。
- `darcy2d` **Darcy 流** · `−∇·(a∇u) = f`  
  渗透率场、源项 → 稳态解。齐次 Dirichlet 边界，面系数调和平均的五点通量离散与稀疏直接求解。
- `reaction_diffusion2d` **Logistic 反应扩散** · `∂ₜu = DΔu + ru(1 − u)`  
  初值、扩散系数、反应率 → 解轨迹。双向周期边界，Strang 分裂、FFT 扩散推进和精确 logistic 反应子步。
- `allen_cahn2d` **Allen–Cahn** · `∂ₜu = DΔu + r(u − u³)`  
  初值、扩散系数、反应率 → 解轨迹。双向周期边界，Strang 分裂、FFT 扩散推进和精确立方反应子步。

## 数据与训练

| HDF5 路径 | 含义 |
| --- | --- |
| `inputs` | `(N, C, X)` 或 `(N, C, Y, X)`。每个标量系数扩展为一个空间常数通道。 |
| `targets` | 稳态形状为 `(N, 1, …)`，时变为 `(N, T, 1, …)`。最后一到两个轴是空间，轨迹第一个快照为 `u` 的初值。 |
| `grid` | 坐标向量 `x`，以及适用时的 `y` 和 `t`。二维空间轴顺序为 `(y, x)`。 |
| `splits` | `train`、`val`、`test` 三组互斥的零基样本索引，覆盖全部样本。默认比例约为 80%、10%、10%。 |

文件属性记录输入通道与数组轴的顺序、边界、网格布点、生成参数和格式版本。周期网格的最后一点小于 1。Burgers 和平流方程的周期单元以 `grid/x` 为中心，第一个单元跨越周期接缝。零 Dirichlet 网格含所有边界节点。

```python
import h5py

with h5py.File("data/burgers1d.h5", "r") as data:
    batch_ids = data["splits/train"][:16]
    initial_and_parameters = data["inputs"][batch_ids]
    next_snapshots = data["targets"][batch_ids, 1:]
```

可用稳态输入预测整个解场，也可用时变输入预测整个轨迹或指定时刻。按轨迹保留原有样本划分，在训练集上估计归一化统计量。固定生成参数、种子和软件环境即可重现样本和划分。

## 采样与精度

- 一维和二维 Poisson 使用随机低频正弦源项。Darcy 使用独立随机低频场生成正渗透率和源项。
- 热方程、Burgers、平流和波动方程使用随机低频 Fourier 初值。热方程的 `κ` 在 0.005 至 0.05 内均匀采样，Burgers 的 `ν` 在 0.001 至 0.02 内均匀采样。平流速度的绝对值在 0.2 至 1.5 内均匀采样，正负号等概率。波动方程独立采样初始位移和速度场，波速在 0.5 至 2.0 内均匀采样。
- Logistic 反应扩散将周期随机场映射到 0 和 1 之间，Allen–Cahn 将其映射到 −1 和 1 之间。两者的 `r` 均在 0.5 至 3.0 内均匀采样，`D` 的采样区间分别为 0.001 至 0.02、0.001 至 0.01。

默认网格用于快速生成样本。标签精度由离散方法与分辨率决定。对低黏性 Burgers 的陡峭过渡层，生成基准标签前应检查加密网格下的解。测试覆盖解析模态、制造解、网格加密、守恒、解的取值范围，以及数据格式与划分的可复现性。
