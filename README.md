# 光谱数据提取与跨仪器建模分析系统 V1.0

Hyperspectral / NIR Data Extraction and Cross-Instrument Modeling Analysis System

本项目是一套用于高光谱与近红外数据分析的桌面软件，覆盖谱图提取、模型训练、跨仪器校准、校正包训练和批量预测等流程。

## 快速启动

### Windows 双击启动

双击项目根目录中的 `启动软件.bat`。

- 首次启动会自动创建本地虚拟环境 `.venv` 并安装依赖，所需时间取决于网络环境。
- 后续启动会复用本地环境，直接打开软件。
- 不要连同 `.venv` 一起复制到其他电脑；启动器检测到无效环境后会自动重建。
- 虚拟环境、日志、模型和输出结果均不会被 Git 跟踪。

### 命令行启动

建议使用 Python 3.10 至 3.12。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

如需使用 XGBoost 或 LightGBM 模型，可额外安装：

```powershell
python -m pip install xgboost lightgbm
```

## 功能模块

### 1. 数据提取

- 支持 ENVI 格式（`.hdr` 与 `.spe`、`.dat`、`.raw`）。
- 支持自动分割、筛选、排序以及目录批量提取。
- 可导出 CSV 与 Excel 文件。

### 2. 模型训练

- 预处理：SNV、MSC、SG、Detrend、AsLSBaseline、WaveletDenoise 及自定义组合链。
- 波段选择：全波段、方差、相关性、互信息、随机森林重要性、LASSO、PLS-VIP、CARS、SPA、UVE、共识选择等。
- 模型：PLS-DA、SVM、随机森林、ExtraTrees、GBDT、XGBoost、LightGBM、KNN、LDA、逻辑回归与 Stacking。
- 支持自动组合遍历、交叉验证、综合评分排名和模型保存。

### 3. 数据校准

- 支持 Mean-Std、CORAL、SBC、DS、PDS、分段 DS、PCA 系列、CCA、TCA、岭正则 DS 和 DS-PCR 等方法。
- IS-PAT 在逐行配对样本上自动搜索整数主成分数 `K=10–30`，默认执行 5×5 重复交叉验证，并在得分相同时选择较小 K。
- 支持源域建模、目标域迁移、源模型预测和评估对比。

### 4. 校正包与预测

- 校正包记录校准方法、超参数、交叉验证得分、映射矩阵和模型信息。
- 支持表格预测、高光谱图像分类图、批量快速判断、Excel/CSV 导出与 HTML 分析报告。

### 5. 工作流与项目管理

- 提供五阶段流程向导和中英文界面切换。
- 支持 `.hsproj` 项目文件、参数预设、持久化任务队列和模型包管理。
- 支持任务恢复、失败重试、模型快照和回滚。

## 目录结构

```text
hyperspec_nir_system/
├── main.py                  # 程序入口
├── app.py                   # 应用上下文
├── 启动软件.bat             # Windows 快速启动入口
├── requirements.txt         # 运行依赖
├── config/                  # 默认配置
├── core/                    # 提取、训练、校准与预测核心逻辑
├── gui/                     # 界面、控件、页面和控制器
├── workers/                 # 后台线程任务
├── utils/                   # 通用工具
├── resources/               # 样式和资源
├── data/                    # N1-N3 训练、测试和逐粒配对谱表
├── tests/                   # 自动化测试
├── build_windows.ps1        # Windows 打包脚本
└── HyperSpec_NIR_System.spec
```

## 数据与输出

软件运行时会在项目根目录创建 `outputs/`，用于保存日志、缓存、训练模型、预测结果和分析报告。该目录已在 `.gitignore` 中排除。

仓库包含源代码、默认配置、资源、测试，以及 `data/` 下用于模型训练、独立测试和逐粒配对校准的 N1-N3 近红外谱表。`data/README.md` 说明了各文件对应的仪器和用途。

仓库不包含：

- 原始高光谱图像文件（`.spe`、`.dat` 等）；
- 本地虚拟环境；
- Python 编译缓存；
- PyInstaller 构建产物和历史发布包；
- 训练模型与预测结果；
- 本地日志和测试截图。

原始高光谱图像文件体积较大，未纳入 Git 仓库。如研究需要原始图像，请发送邮件至 `2020303090220@cau.edu.cn`，并简要说明使用用途；原始文件将通过合适的方式提供。

## 构建 Windows 程序

在 Windows PowerShell 中执行：

```powershell
powershell -ExecutionPolicy Bypass -File .\build_windows.ps1
```

构建完成后，可执行文件位于 `dist/HyperSpec_NIR_System.exe`。该文件体积较大，默认不提交到 Git 仓库，建议通过 GitHub Releases 单独发布。

## 测试

```powershell
python -m pip install pytest
python -m pytest -q
```

## 引用

本仓库的源代码与数据表用于配套论文 *Individual-seed paired affine transfer for cross-instrument spectral calibration and software deployment in single-seed detection*。论文正式发表后，请优先引用期刊版本，并在方法或数据使用说明中同时给出本仓库链接及所使用数据的提交版本。

## 技术栈

- Python 3.10 至 3.12
- PySide6
- NumPy、Pandas、SciPy
- scikit-learn
- Matplotlib
- PyWavelets
- Spectral Python

## 许可证

许可证无需申请、审批或付费；在仓库中保留相应许可证文本和版权声明即可。

- `core/`、`gui/`、`workers/`、`utils/`、`tests/` 等源代码、配置文件与文档采用 MIT License，完整文本见根目录 `LICENSE`。
- `data/` 目录中的训练集、测试集和逐粒配对数据表采用 Creative Commons Attribution 4.0 International（CC BY 4.0），完整说明见 `data/LICENSE`。使用时须注明作者、数据来源与许可证，并链接到许可证全文。
- Python 依赖、Qt/PySide6 及其他第三方组件继续适用其各自许可证，详见对应软件包中的许可证文件。
- 原始高光谱图像不包含在本仓库中，不自动适用上述数据许可证；如需使用，请按“数据与输出”一节联系作者并取得书面许可。

论文投稿、归档或公开发布时，应确保仓库页面可公开访问，并在 `Data availability` 中引用固定提交版本，避免仅引用会随更新变化的默认分支。

## 说明

本仓库已排除本机路径、运行日志、缓存和多轮打包副本，可直接作为 GitHub 源码仓库的基础版本。
