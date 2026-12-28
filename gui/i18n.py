"""Runtime Chinese/English UI translation."""
from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QSettings, QTimer, Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QComboBox,
    QDialog,
    QGroupBox,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QTabBar,
    QTabWidget,
    QTextEdit,
    QWidget,
)


LANGUAGE_ZH = "zh"
LANGUAGE_EN = "en"

_SOURCE_ROLE = int(Qt.UserRole) + 101
_LAST_OUTPUT_ROLE = int(Qt.UserRole) + 102
APP_NAME_EN = "Pair Bridge"


_TRANSLATIONS = {
    # Application and navigation
    "光谱数据提取与跨仪器建模分析系统V1.0": APP_NAME_EN,
    "<h2>光谱数据提取与跨仪器建模分析系统V1.0</h2>": (
        f"<h2>{APP_NAME_EN}</h2>"
    ),
    "主工具栏": "Main Toolbar",
    "数据提取": "Data Extraction",
    "模型训练": "Model Training",
    "数据校正": "Data Calibration",
    "训练校正包": "Calibration Pack",
    "模型判断": "Model Prediction",
    "新建任务": "New Task",
    "打开项目": "Open Project",
    "保存项目": "Save Project",
    "最近项目": "Recent Projects",
    "暂无最近项目": "No Recent Projects",
    "流程向导": "Workflow Guide",
    "任务队列": "Task Queue",
    "模型包管理": "Model Packages",
    "打开输出目录": "Open Outputs",
    "打开日志目录": "Open Logs",
    "适应屏幕": "Fit to Screen",
    "帮助": "Help",
    "关于": "About",
    "就绪": "Ready",
    # Common controls
    "浏览": "Browse",
    "选择路径...": "Select a path...",
    "选择目录": "Select Folder",
    "选择文件": "Select File",
    "保存文件": "Save File",
    "全选": "Select All",
    "清空": "Clear",
    "推荐": "Recommended",
    "删除": "Delete",
    "添加": "Add",
    "确定": "OK",
    "取消": "Cancel",
    "关闭": "Close",
    "停止": "Stop",
    "保存预设": "Save Preset",
    "当前参数": "Current Settings",
    "选择参数预设": "Select Preset",
    "启用自定义波段范围": "Enable Custom Wavelength Range",
    "启用自定义波段范围设置": "Enable Custom Wavelength Range",
    "下限:": "Minimum:",
    "上限:": "Maximum:",
    "端点无完全对应波段时自动选择最近波段": (
        "Use the nearest available band when an endpoint is not an "
        "exact match"
    ),
    "上下限没有完全对应的波长时，分别自动选择最近的可用波段": (
        "Automatically use the nearest available band when either "
        "endpoint is not an exact match"
    ),
    "自定义波段范围下限不能大于上限": (
        "The custom wavelength minimum cannot exceed the maximum"
    ),
    "适应窗口": "Fit to Window",
    "原始大小": "Original Size",
    "图像查看": "Image Viewer",
    "导出PNG": "Export PNG",
    "导出图像": "Export Image",
    # Extraction page
    "文件设置": "File Settings",
    "输入根目录": "Input Root Folder",
    "输入目录:": "Input Folder:",
    "输出目录:": "Output Folder:",
    "输出目录": "Output Folder",
    "图像类型:": "Image Type:",
    "自动识别": "Auto Detect",
    "高光谱 ENVI(.hdr+.raw)": "Hyperspectral ENVI (.hdr+.raw)",
    "近红外多波段图像": "NIR Multiband Image",
    "选项:": "Options:",
    "递归搜索": "Search Subfolders",
    "保存可视化图": "Save Visualization",
    "导出Excel": "Export Excel",
    "导出CSV": "Export CSV",
    "分割参数": "Segmentation Parameters",
    "参考波长:": "Reference Wavelength:",
    "输入目标波长(nm)，将自动匹配最近的波段索引": (
        "Enter the target wavelength (nm); the nearest band will be selected"
    ),
    "阈值方式:": "Threshold Method:",
    "固定阈值": "Fixed Threshold",
    "自适应阈值": "Adaptive Threshold",
    "固定阈值:": "Fixed Threshold:",
    "最小面积:": "Minimum Area:",
    "最大面积:": "Maximum Area:",
    "开运算核:": "Opening Kernel:",
    "闭运算核:": "Closing Kernel:",
    "填孔": "Fill Holes",
    "去除边缘": "Remove Edges",
    "距离阈值:": "Distance Threshold:",
    "每行数量:": "Items per Row:",
    "允许空缺位": "Allow Empty Positions",
    "开启后按实际行间距分组；某行少于设定数量时保持该行独立，"
    "不对空缺位补号。": (
        "Group by actual row spacing. A row with fewer items remains "
        "independent and missing positions are not numbered."
    ),
    "预览模式:": "Preview Mode:",
    "单波段": "Single Band",
    "RGB三波段": "RGB Three-Band",
    "下采样比:": "Downsample Ratio:",
    "快速预览": "Fast Preview",
    "扫描文件": "Scan Files",
    "提取单张图像": "Extract Single Image",
    "选择单张ENVI图像": "Select Single ENVI Image",
    "预览分割": "Preview Segmentation",
    "开始批量提取": "Start Batch Extraction",
    "发送到训练页": "Send to Training",
    "扫描文件列表 (点击预览)": "Scanned Files (click to preview)",
    "图片预览 (点击放大)": "Image Preview (click to enlarge)",
    "提取结果预览": "Extraction Results",
    "运行日志": "Run Log",
    "参考波段图": "Reference Band",
    "二值化结果": "Binary Result",
    "分割轮廓图": "Segmentation Outline",
    "编号结果图": "Numbered Result",
    "图像": "Image",
    # Training page
    "数据设置": "Data Settings",
    "数据文件": "Data File",
    "数据文件:": "Data File:",
    "标签列:": "Label Column:",
    "分组列:": "Group Column:",
    "加载表头": "Load Headers",
    "数据体检/光谱预览": "Data Check / Spectrum Preview",
    "列设置:": "Column Settings:",
    "预处理方法:": "Preprocessing Methods:",
    "波段筛选:": "Band Selection:",
    "模型:": "Models:",
    "训练设置": "Training Settings",
    "CV折数:": "CV Folds:",
    "随机种子:": "Random Seed:",
    "TopN保存数:": "Top N Models:",
    "自定义波段:": "Custom Wavelength Range:",
    "保存混淆矩阵": "Save Confusion Matrix",
    "自定义预处理链": "Custom Preprocessing Chain",
    "保存方案": "Save Scheme",
    "开始训练": "Start Training",
    "停止训练": "Stop Training",
    "发送到校正页": "Send to Calibration",
    "训练结果表": "Training Results",
    "参数结果表": "Parameter Results",
    "排行图": "Ranking Chart",
    "混淆矩阵": "Confusion Matrix",
    "日志": "Log",
    "(无)": "(None)",
    # Calibration and calibration package
    "数据输入": "Data Input",
    "源域数据": "Source Domain Data",
    "源域数据:": "Source Domain Data:",
    "目标域数据1": "Target Domain Data 1",
    "目标域数据2": "Target Domain Data 2",
    "目标域1:": "Target Domain 1:",
    "目标域2:": "Target Domain 2:",
    "迁移方法:": "Transfer Methods:",
    "校正设置": "Calibration Settings",
    "PDS半窗口:": "PDS Half-Window:",
    "TopN保存:": "Top N Models:",
    "外部测试集(x/类):": "External Test Set (x/class):",
    "每个类别分出x个样本作为外部测试集（不参与训练）": (
        "Hold out x samples per class for external testing "
        "(not used for training)"
    ),
    "校正样本(y/类):": "Calibration Samples (y/class):",
    "每个类别选前y个样本用于校正（不参与训练）": (
        "Use the first y samples per class for calibration "
        "(not used for training)"
    ),
    "自动波长对齐": "Automatic Wavelength Alignment",
    "无校正": "No Calibration",
    "DS（最小范数）": "DS (Minimum Norm)",
    "分段DS": "Piecewise DS",
    "DS（岭正则，CV选参）": "Ridge DS (CV-tuned)",
    "DS-PCR（CV选主成分）": "DS-PCR (CV Components)",
    "开始校正搜索": "Start Calibration Search",
    "发送到预测页": "Send to Prediction",
    "结果总表": "Result Summary",
    "方法对比图": "Method Comparison",
    "数据输入 (A=源域, B=目标域；训练 B→A 校正包)": (
        "Data Input (A = source, B = target; train a B-to-A calibration pack)"
    ),
    "仪器A 源域数据": "Instrument A Source Data",
    "仪器A(源域):": "Instrument A (Source):",
    "仪器B 目标域数据": "Instrument B Target Data",
    "仪器B(目标域):": "Instrument B (Target):",
    "校正方法:": "Calibration Method:",
    "IS-PAT 逐行配对 (A、B 每行一一对应)": (
        "IS-PAT Row Matching (A and B rows correspond one-to-one)"
    ),
    "IS-PAT 自动选择 K (10-30，5 次重复 CV)": (
        "IS-PAT Automatic K (10-30, 5-Repeat CV)"
    ),
    "主成分数 K:": "Component Count K:",
    "PDS窗口:": "PDS Window:",
    "岭正则DS与DS-PCR仅使用配对校正样本选择超参数": (
        "Ridge DS and DS-PCR select hyperparameters using only the "
        "paired calibration samples"
    ),
    "选参CV折数:": "Selection CV Folds:",
    "开始训练校正包": "Train Calibration Pack",
    "发送到模型判断页": "Send to Model Prediction",
    "校正包摘要:": "Calibration Pack Summary:",
    "说明：\n"
    "· 校正方法与「模型校正」使用同一套算法。\n"
    "· A、B 波长可不同，将自动把 B 插值到 A 的波长轴。\n"
    "· 勾选逐行配对时，A、B 前 N 行按同一样品一一对应做监督校正\n"
        "  (对 IS-PAT、DS、岭正则DS、DS-PCR 等配对方法生效)。\n"
        "· IS-PAT 默认在 K=10-30 上执行 5×5 重复交叉验证，同分取较小 K。\n"
    "· 岭正则DS选择正则强度，DS-PCR选择主成分数；两者均只使用\n"
    "  当前配对校正样本完成交叉验证，独立测试数据不参与选参。\n"
    "· 保存的校正包可在「模型判断」页加载：先把待判断数据迁移到\n"
    "  源域 A，再进行模型判断。": (
        "Notes:\n"
        "· This page uses the same calibration algorithms as Model Calibration.\n"
        "· A and B may use different wavelengths; B is interpolated to A's axis.\n"
        "· With row matching enabled, the first N rows of A and B are treated "
        "as corresponding samples for supervised calibration\n"
        "  (effective for IS-PAT, DS, Ridge DS, DS-PCR, and similar methods).\n"
        "· IS-PAT searches K=10-30 with 5×5 repeated cross-validation and "
        "selects the smaller K on ties.\n"
        "· Ridge DS selects regularization strength and DS-PCR selects the "
        "number of components; both use only the\n"
        "  current paired calibration samples for cross-validation. Independent "
        "test data is not used for selection.\n"
        "· A saved calibration pack can be loaded on Model Prediction after "
        "target data is transferred to source domain A."
    ),
    # Prediction page
    "输入设置": "Input Settings",
    "待预测数据": "Data to Predict",
    "数据/图像:": "Data / Image:",
    "输入文件夹:": "Input Folder:",
    "模型包": "Model Package",
    "模型包:": "Model Package:",
    "校正包(可选)": "Calibration Pack (optional)",
    "校正包:": "Calibration Pack:",
    "判断入口": "Prediction Entry",
    "查看": "Review Results",
    "审阅": "Review",
    "快速判断": "Quick Predict",
    "包含子文件夹": "Include Subfolders",
    "预测配置": "Prediction Settings",
    "预测模式:": "Prediction Mode:",
    "表格预测": "Tabular Prediction",
    "图像预测": "Image Prediction",
    "自动识别波长列": "Auto-detect Wavelength Columns",
    "启用波长对齐": "Enable Wavelength Alignment",
    "输出概率": "Output Probabilities",
    "模型信息": "Model Information",
    "种子审阅": "Seed Review",
    "种子:": "Seed:",
    "标号:": "Label:",
    "加入模型并重新建模": "Add to Model and Retrain",
    "加载模型信息": "Load Model Information",
    "开始预测": "Start Prediction",
    "开始查看": "Start Review Results",
    "开始审阅": "Start Review",
    "开始快速判断": "Start Quick Prediction",
    "导出结果": "Export Results",
    "导出模型判断结果": "Export Prediction Results",
    "导出模型判断分析报告": "Export Prediction Report",
    "生成分析报告": "Generate Report",
    "快速判断概况": "Quick Prediction Summary",
    "扫描文件:": "Scanned Files:",
    "成功:": "Succeeded:",
    "失败:": "Failed:",
    "判断记录:": "Prediction Records:",
    "汇总文件:": "Summary File:",
    "结果筛选": "Result Filters",
    "类别:": "Class:",
    "仅失败文件": "Failed Files Only",
    "仅低置信度": "Low Confidence Only",
    "打开源文件": "Open Source File",
    "识别汇总": "Prediction Summary",
    "文件明细": "File Details",
    "类别统计": "Class Statistics",
    "判断条件": "Decision Conditions",
    "预测结果表": "Prediction Results",
    "类别概率明细": "Class Probability Details",
    "结果解释": "Result Explanation",
    "低置信度记录": "Low-Confidence Records",
    # Dialog and status text
    "分析流程向导": "Analysis Workflow Guide",
    "分析流程": "Analysis Workflow",
    "进入当前步骤": "Go to Current Step",
    "扫描高光谱图像，完成分割、编号并输出光谱表。": (
        "Scan hyperspectral images, segment and number regions, then "
        "export spectrum tables."
    ),
    "加载光谱表，选择预处理、波段和模型组合。": (
        "Load a spectrum table and choose preprocessing, band selection, "
        "and model combinations."
    ),
    "比较多仪器迁移方法并生成跨仪器模型。": (
        "Compare multi-instrument transfer methods and build a "
        "cross-instrument model."
    ),
    "训练独立的 B→A 校正包，供新仪器数据使用。": (
        "Train an independent B-to-A calibration pack for new "
        "instrument data."
    ),
    "查看、审阅或批量快速判断新数据。": (
        "View results, review samples, or run batch quick prediction "
        "on new data."
    ),
    "已完成": "Completed",
    "待完成": "Pending",
    "当前状态：": "Current status: ",
    "已有可用结果": "Results available",
    "尚未完成": "Not completed",
    "数据体检与光谱波段预览。": "Data quality check and spectrum preview.",
    "数据体检与波段预览": "Data Check and Wavelength Preview",
    "数据体检报告": "Data Check Report",
    "应用范围": "Apply Range",
    "没有足够的波长数据用于绘图": (
        "Not enough wavelength data to draw the chart"
    ),
    "平均光谱": "Mean Spectrum",
    "请求范围": "Requested Range",
    "后台任务按队列顺序执行": "Background tasks run in queue order",
    "添加当前页面": "Add Current Page",
    "开始执行队列": "Run Queue",
    "取消当前任务": "Cancel Current Task",
    "失败重试": "Retry Failed",
    "清理已结束": "Clear Finished",
    "待执行": "Pending",
    "执行中": "Running",
    "失败": "Failed",
    "已取消": "Cancelled",
    "名称": "Name",
    "阶段": "Stage",
    "状态": "Status",
    "创建时间": "Created",
    "创建时间:": "Created:",
    "更新时间": "Updated",
    "说明": "Details",
    "模型扫描目录": "Model Scan Folder",
    "扫描模型": "Scan Models",
    "模型详情": "Model Details",
    "使用选中模型": "Use Selected Model",
    "创建快照": "Create Snapshot",
    "回滚快照": "Restore Snapshot",
    "打开目录": "Open Folder",
    "模型目录": "Model Folder",
    "模型": "Model",
    "准确率": "Accuracy",
    "波段数": "Bands",
    "审阅数": "Reviews",
    "请先选择模型": "Select a model first",
    "快照完成": "Snapshot Complete",
    "快照失败": "Snapshot Failed",
    "回滚模型": "Restore Model",
    "确认回滚": "Confirm Restore",
    "回滚前会自动保存当前状态。是否继续？": (
        "The current state will be saved before restoring. Continue?"
    ),
    "回滚完成": "Restore Complete",
    "回滚失败": "Restore Failed",
    "当前模型没有可用快照": "No snapshots are available for this model",
    "选择快照:": "Select Snapshot:",
    "模型名称": "Model Name",
    "模型名称:": "Model Name:",
    "预处理方法": "Preprocessing Method",
    "预处理方法:": "Preprocessing Method:",
    "波段筛选": "Band Selection",
    "波段筛选:": "Band Selection:",
    "校正方法": "Calibration Method",
    "校正方法:": "Calibration Method:",
    "波长轴长度": "Wavelength Axis Length",
    "波长轴长度:": "Wavelength Axis Length:",
    "选定波段数": "Selected Bands",
    "选定波段数:": "Selected Bands:",
    "类别列表": "Class Labels",
    "类别列表:": "Class Labels:",
    "任务ID": "Task ID",
    "任务ID:": "Task ID:",
    # Messages and dynamic controller text
    "清空当前页面的文件与输出路径并开始新任务？参数设置会保留。": (
        "Clear file and output paths on all pages and start a new task? "
        "Parameter settings will be kept."
    ),
    "已新建空白任务": "Started a new blank task",
    "打开 HyperSpec NIR 项目": "Open Pair Bridge Project",
    "保存 HyperSpec NIR 项目": "Save Pair Bridge Project",
    "HyperSpec NIR 项目 (*.hsproj);;所有文件 (*)": (
        "Pair Bridge Project (*.hsproj);;All Files (*)"
    ),
    "HyperSpec NIR 项目 (*.hsproj)": (
        "Pair Bridge Project (*.hsproj)"
    ),
    "表格 (*.xlsx *.csv)": "Tables (*.xlsx *.csv)",
    "表格文件 (*.xlsx *.csv)": "Table Files (*.xlsx *.csv)",
    "数据文件 (*.xlsx *.csv *.hdr)": (
        "Data Files (*.xlsx *.csv *.hdr)"
    ),
    "ENVI头文件 (*.hdr);;所有文件 (*)": (
        "ENVI Header (*.hdr);;All Files (*)"
    ),
    "Excel 工作簿 (*.xlsx);;CSV 数据 (*.csv)": (
        "Excel Workbook (*.xlsx);;CSV Data (*.csv)"
    ),
    "HTML 报告 (*.html)": "HTML Report (*.html)",
    "PNG图像 (*.png)": "PNG Image (*.png)",
    "打开项目失败": "Failed to Open Project",
    "保存项目失败": "Failed to Save Project",
    "请先选择提取输入目录": "Select the extraction input folder first",
    "请先选择训练数据文件": "Select the training data file first",
    "请先选择源域和至少一个目标域文件": (
        "Select a source domain file and at least one target domain file"
    ),
    "请先选择仪器A和仪器B数据": (
        "Select Instrument A and Instrument B data"
    ),
    "请先选择快速判断输入文件夹": (
        "Select the quick prediction input folder first"
    ),
    "任务队列中没有待执行任务": "There are no pending queue tasks",
    "任务未能启动": "The task could not start",
    "队列任务完成": "Queue task completed",
    "保存预设失败": "Failed to Save Preset",
    "删除预设": "Delete Preset",
    "保存训练预设": "Save Training Preset",
    "保存校正预设": "Save Calibration Preset",
    "保存校正包预设": "Save Calibration Pack Preset",
    "预设名称:": "Preset name:",
    "添加自定义预处理链": "Add Custom Preprocessing Chain",
    "输入预处理组合（用+连接）:\n可用: {methods}\n例如: SNV+SG1+Detrend": (
        "Enter preprocessing methods joined with +:\nAvailable: "
        "{methods}\nExample: SNV+SG1+Detrend"
    ),
    "请先选择数据文件": "Select a data file first",
    "请先加载表头并选择标签列": (
        "Load headers and select a label column first"
    ),
    "请先选择源域数据文件": "Select a source domain data file first",
    "请选择源域数据": "Select source domain data",
    "请至少选择一个目标域数据": (
        "Select at least one target domain dataset"
    ),
    "请选择仪器A(源域)数据": "Select Instrument A (source) data",
    "请选择仪器B(目标域)数据": "Select Instrument B (target) data",
    "请先选择模型包目录": "Select a model package folder first",
    "请选择模型包目录": "Select a model package folder",
    "请选择待预测数据文件": "Select a data file to predict",
    "请选择快速判断输入文件夹": "Select a quick prediction input folder",
    "未找到模型元数据文件(metadata.json)": (
        "Model metadata file (metadata.json) was not found"
    ),
    "审阅模式仅支持ENVI高光谱图像(.hdr)": (
        "Review mode supports ENVI hyperspectral images (.hdr) only"
    ),
    "选择包含高光谱图像或表格的文件夹": (
        "Choose a folder containing hyperspectral images or tables"
    ),
    "请先在审阅入口完成一次图像预测": (
        "Complete an image prediction in Review mode first"
    ),
    "请选择种子并填写标号": "Select a seed and enter a label",
    "未找到选中种子的光谱": "The selected seed spectrum was not found",
    "确认审阅": "Confirm Review",
    "审阅光谱数据不可用": "Review spectrum data is unavailable",
    "审阅更新失败": "Review Update Failed",
    "生成报告失败": "Failed to Generate Report",
    "导出失败": "Export Failed",
    "报告已生成": "Report Generated",
    "导出完成": "Export Complete",
    "当前没有可导出的模型判断结果": (
        "There are no prediction results to export"
    ),
    "当前没有可生成报告的判断结果": (
        "There are no prediction results for a report"
    ),
    "当前结果没有可定位的源文件": (
        "The current result has no source file to open"
    ),
    "当前还没有可打开的输出目录": (
        "No output folder is available to open"
    ),
    "全部类别": "All Classes",
    "当前没有可发送的数据文件": "There is no data file to send",
    "训练配置已发送到数据校正页": (
        "Training settings were sent to Data Calibration"
    ),
    "没有可发送的模型": "There is no model to send",
    "自定义波段范围下限不能大于上限": (
        "The custom wavelength minimum cannot exceed the maximum"
    ),
    "只有失败或已取消的任务可以重试。": (
        "Only failed or cancelled tasks can be retried."
    ),
    "当前没有可导出的预测结果表": (
        "There is no prediction result table to export"
    ),
    "当前结果未包含概率信息": (
        "The current result does not contain probability information"
    ),
    "版本: 1.0.0": "Version: 1.0.0",
    "功能: 数据提取 | 模型训练 | 数据校正 | 模型判断": (
        "Features: Data Extraction | Model Training | Data Calibration | "
        "Model Prediction"
    ),
    "框架: PySide6 + scikit-learn + numpy": (
        "Framework: PySide6 + scikit-learn + numpy"
    ),
    # Table and report column names
    "项目": "Item",
    "内容": "Content",
    "数量": "Count",
    "预测类别": "Predicted Class",
    "最大概率": "Max Probability",
    "文件": "File",
    "文件类型": "File Type",
    "相对路径": "Relative Path",
    "模型原始类别": "Original Class",
    "样本编号": "Sample ID",
    "区域编号": "Region ID",
    "种子编号": "Seed ID",
    "成功": "Succeeded",
    "是": "Yes",
    "否": "No",
    "类别分布": "Class Distribution",
    "检查结论": "Check Conclusion",
    "数据概况": "Data Overview",
    "质量检查": "Quality Check",
    "尺寸": "Size",
    "候选区域": "Candidate Regions",
    "有效种子": "Valid Seeds",
    "分组": "Group",
    "路径:": "Path:",
    "创建时间:": "Created:",
    "类别:": "Classes:",
    "最近重训:": "Last Retrained:",
    "审阅修订:": "Reviews:",
    "模型信息：": "Model Information:",
    "预处理:": "Preprocessing:",
    "训练样本:": "Training Samples:",
    "已保存": "Saved",
    "未保存": "Not Saved",
    "性能指标:": "Performance Metrics:",
    "波段数:": "Bands:",
    "类别数:": "Classes:",
}


_PREFIX_TRANSLATIONS = (
    ("错误: ", "Error: "),
    ("队列任务失败: ", "Queue task failed: "),
    ("任务已加入队列: ", "Task added to queue: "),
    ("正在执行队列任务: ", "Running queue task: "),
    ("已打开项目: ", "Project opened: "),
    ("项目已保存: ", "Project saved: "),
    ("已接收模型: ", "Model received: "),
    ("已接收数据文件: ", "Data file received: "),
    ("已接收数据: ", "Data received: "),
    ("已接收校正包: ", "Calibration pack received: "),
    ("已选择模型包: ", "Model package selected: "),
    ("已加载训练参数预设: ", "Training preset loaded: "),
    ("已加载校正参数预设: ", "Calibration preset loaded: "),
    ("已加载校正包参数预设: ", "Calibration pack preset loaded: "),
    ("训练参数预设已保存: ", "Training preset saved: "),
    ("校正参数预设已保存: ", "Calibration preset saved: "),
    ("校正包参数预设已保存: ", "Calibration pack preset saved: "),
    ("删除训练参数预设“", "Delete training preset \""),
    ("删除校正参数预设“", "Delete calibration preset \""),
    ("删除校正包参数预设“", "Delete calibration pack preset \""),
    ("扫描完成: ", "Scan complete: "),
    ("表头加载成功: ", "Headers loaded: "),
    ("其中", "including "),
    ("个属性列, ", " attribute columns, "),
    ("个波长列", " wavelength columns"),
    ("预览完成: 检测到", "Preview complete: detected "),
    ("个有效区域 ", " valid regions "),
    ("训练配置: ", "Training configuration: "),
    ("种预处理 × ", " preprocessing methods × "),
    ("种波段选择 × ", " band-selection methods × "),
    ("种模型 = ", " models = "),
    ("种组合", " combinations"),
    ("自定义波段范围: ", "Custom wavelength range: "),
    ("，端点将匹配最近波段", "; endpoints will use the nearest bands"),
    ("已创建模型快照:\n", "Model snapshot created:\n"),
    ("模型已恢复。\n回滚前状态保存在:\n", (
        "Model restored.\nThe previous state was saved at:\n"
    )),
    ("分析报告已生成: ", "Analysis report generated: "),
    ("分析报告已保存到:\n", "Analysis report saved to:\n"),
    ("结果已导出: ", "Results exported: "),
    ("模型判断结果已导出到:\n", "Prediction results exported to:\n"),
    ("汇总 Excel: ", "Summary Excel: "),
    ("已发送校正包到模型判断页: ", (
        "Calibration pack sent to Model Prediction: "
    )),
    ("已发送最佳模型到模型判断页: ", (
        "Best model sent to Model Prediction: "
    )),
    ("已接收校正包: ", "Calibration pack received: "),
    ("已接收训练配置", "Training configuration received"),
    ("已接收数据输入路径", "Data input paths received"),
    ("训练开始...", "Training started..."),
    ("训练完成!", "Training complete!"),
    ("训练完成", "Training complete"),
    ("训练未完成", "Training incomplete"),
    ("校正搜索完成!", "Calibration search complete!"),
    ("校正搜索完成", "Calibration search complete"),
    ("校正未完成", "Calibration incomplete"),
    ("校准搜索开始...", "Calibration search started..."),
    ("校正包训练完成!", "Calibration pack training complete!"),
    ("校正包训练完成", "Calibration pack training complete"),
    ("校正包未完成", "Calibration pack incomplete"),
    ("训练校正包开始...", "Calibration pack training started..."),
    ("预测开始...", "Prediction started..."),
    ("预测完成!", "Prediction complete!"),
    ("预测完成", "Prediction complete"),
    ("判断未完成", "Prediction incomplete"),
    ("快速判断开始...", "Quick prediction started..."),
    ("快速判断完成!", "Quick prediction complete!"),
    ("快速判断完成", "Quick prediction complete"),
    ("快速判断未完成", "Quick prediction incomplete"),
    ("正在停止...", "Stopping..."),
    ("模型信息加载成功", "Model information loaded"),
    ("模型信息：", "Model Information:"),
    ("模型: ", "Model: "),
    ("预处理: ", "Preprocessing: "),
    ("校正方法: ", "Calibration: "),
    ("训练样本: 已保存", "Training samples: Saved"),
    ("训练样本: 未保存", "Training samples: Not saved"),
    ("审阅修订: ", "Review revisions: "),
    ("性能指标:", "Performance Metrics:"),
    ("波段数: ", "Bands: "),
    ("类别数: ", "Classes: "),
    ("类别: ", "Classes: "),
    ("文件: ", "File: "),
    ("尺寸: ", "Size: "),
    ("候选区域: ", "Candidate Regions: "),
    ("有效种子: ", "Valid Seeds: "),
    ("分组: ", "Group: "),
    ("当前没有可发送的数据文件", "There is no data file to send"),
    ("请先扫描文件", "Scan files first"),
    ("请先选择输入目录", "Select an input folder first"),
    ("请先选择源域数据文件", "Select a source data file first"),
    ("请选择源域数据", "Select source domain data"),
    ("请至少选择一个目标域数据", "Select at least one target dataset"),
    ("请选择待预测数据文件", "Select a data file to predict"),
    ("请选择模型包目录", "Select a model package folder"),
    ("请先选择模型包目录", "Select a model package folder first"),
    ("读取波长信息失败: ", "Failed to read wavelength information: "),
    ("加载表头失败: ", "Failed to load headers: "),
    ("加载模型信息失败: ", "Failed to load model information: "),
    ("预览失败: ", "Preview failed: "),
    ("无效方法: ", "Invalid method: "),
    ("已添加自定义链: ", "Custom chain added: "),
    ("已删除: ", "Deleted: "),
    ("已保存方案到: ", "Scheme saved to: "),
    ("请先选中要删除的项", "Select an item to delete first"),
    ("无自定义链可保存", "There is no custom chain to save"),
    ("数据体检完成，已应用自定义波段范围", (
        "Data check complete; custom wavelength range applied"
    )),
    ("数据体检失败: ", "Data check failed: "),
    ("显示分类图失败: ", "Failed to display classification image: "),
    ("未找到选中种子的光谱", "The selected seed spectrum was not found"),
    ("选择包含高光谱图像或表格的文件夹", (
        "Choose a folder containing hyperspectral images or tables"
    )),
)


class LanguageManager(QObject):
    """Store the active language and refresh existing Qt widgets."""

    def __init__(self, app: QApplication):
        super().__init__(app)
        self.app = app
        settings = QSettings("HyperSpec NIR Lab", "HyperSpec_NIR_System")
        language = str(settings.value("ui/language", LANGUAGE_ZH))
        self._language = (
            language if language in {LANGUAGE_ZH, LANGUAGE_EN}
            else LANGUAGE_ZH
        )
        app.installEventFilter(self)

    @property
    def language(self) -> str:
        return self._language

    def set_language(self, language: str):
        if language not in {LANGUAGE_ZH, LANGUAGE_EN}:
            language = LANGUAGE_ZH
        changed = language != self._language
        self._language = language
        QSettings(
            "HyperSpec NIR Lab", "HyperSpec_NIR_System"
        ).setValue("ui/language", language)
        if changed:
            self.retranslate_all()
            QTimer.singleShot(0, self.retranslate_all)

    def toggle(self):
        self.set_language(
            LANGUAGE_EN
            if self._language == LANGUAGE_ZH
            else LANGUAGE_ZH
        )

    def retranslate_all(self):
        for widget in QApplication.topLevelWidgets():
            retranslate_widget(widget)

    def eventFilter(self, watched, event):
        if (
            event.type() in {QEvent.Show, QEvent.Polish}
            and isinstance(watched, QWidget)
        ):
            retranslate_widget(watched)
        return super().eventFilter(watched, event)


_manager: LanguageManager | None = None


def get_language_manager() -> LanguageManager:
    global _manager
    app = QApplication.instance()
    if app is None:
        raise RuntimeError("QApplication must exist before using i18n")
    if _manager is None:
        _manager = LanguageManager(app)
    return _manager


def current_language() -> str:
    return get_language_manager().language


def tr(text: str) -> str:
    """Translate a source string according to the active language."""
    if not text or current_language() != LANGUAGE_EN:
        return text
    translated = _TRANSLATIONS.get(text)
    if translated is not None:
        return translated
    if "\n" in text:
        return "\n".join(tr(line) for line in text.split("\n"))
    for source, target in _PREFIX_TRANSLATIONS:
        if text == source:
            return target
        if text.startswith(source):
            text = target + text[len(source):]
            break
    return (
        text.replace("列, 其中", " columns, including ")
        .replace("个文件对", " file pairs")
        .replace("个文件", " files")
        .replace("个样本", " samples")
        .replace("个种子", " seeds")
        .replace("个组合", " combinations")
        .replace("个波段", " bands")
        .replace("个类别", " classes")
        .replace("已完成", "Completed")
        .replace("待完成", "Pending")
        .replace("当前状态：", "Current status: ")
        .replace("已有可用结果", "Results available")
        .replace("尚未完成", "Not completed")
        .replace("训练校正包", "Calibration Pack")
        .replace("数据提取", "Data Extraction")
        .replace("模型训练", "Model Training")
        .replace("数据校正", "Data Calibration")
        .replace("模型判断", "Model Prediction")
    )


def set_translatable_text(widget: QTextEdit, text: str):
    """Set text while preserving its source for later language changes."""
    widget.setProperty("_i18n_translate_content", True)
    widget.setProperty("_i18n_source_content", text)
    translated = tr(text)
    widget.setProperty("_i18n_output_content", translated)
    widget.setPlainText(translated)


def _sync_text(obj, key: str, getter, setter):
    current = getter()
    if current is None:
        return
    source_key = f"_i18n_source_{key}"
    output_key = f"_i18n_output_{key}"
    source = obj.property(source_key)
    last_output = obj.property(output_key)
    if not source or current != last_output:
        source = current
        obj.setProperty(source_key, source)
    translated = tr(str(source))
    if current != translated:
        setter(translated)
    obj.setProperty(output_key, translated)


def _retranslate_combo(combo: QComboBox):
    for index in range(combo.count()):
        current = combo.itemText(index)
        source = combo.itemData(index, _SOURCE_ROLE)
        last_output = combo.itemData(index, _LAST_OUTPUT_ROLE)
        if not source or current != last_output:
            source = current
            combo.setItemData(index, source, _SOURCE_ROLE)
        translated = tr(str(source))
        if current != translated:
            combo.setItemText(index, translated)
        combo.setItemData(index, translated, _LAST_OUTPUT_ROLE)


def _retranslate_list(widget: QListWidget):
    for index in range(widget.count()):
        item = widget.item(index)
        current = item.text()
        source = item.data(_SOURCE_ROLE)
        last_output = item.data(_LAST_OUTPUT_ROLE)
        if not source or current != last_output:
            source = current
            item.setData(_SOURCE_ROLE, source)
        translated = tr(str(source))
        if current != translated:
            item.setText(translated)
        item.setData(_LAST_OUTPUT_ROLE, translated)


def _retranslate_tabs(tabs: QTabWidget):
    for index in range(tabs.count()):
        current = tabs.tabText(index)
        last_output = tabs.property(f"_i18n_tab_output_{index}")
        source = tabs.property(f"_i18n_tab_source_{index}")
        if not source or current != last_output:
            source = current
            tabs.setProperty(f"_i18n_tab_source_{index}", source)
        translated = tr(str(source))
        if current != translated:
            tabs.setTabText(index, translated)
        tabs.setProperty(f"_i18n_tab_output_{index}", translated)


def _retranslate_tab_bar(tab_bar: QTabBar):
    for index in range(tab_bar.count()):
        current = tab_bar.tabText(index)
        last_output = tab_bar.property(f"_i18n_tab_output_{index}")
        source = tab_bar.property(f"_i18n_tab_source_{index}")
        if not source or current != last_output:
            source = current
            tab_bar.setProperty(f"_i18n_tab_source_{index}", source)
        translated = tr(str(source))
        if current != translated:
            tab_bar.setTabText(index, translated)
        tab_bar.setProperty(f"_i18n_tab_output_{index}", translated)


def retranslate_widget(root: QWidget):
    """Translate a widget subtree without changing business values."""
    if root is None or root.property("_i18n_skip"):
        return

    objects = [root, *root.findChildren(QWidget)]
    for obj in objects:
        if obj.property("_i18n_skip"):
            continue
        if isinstance(obj, QMainWindow):
            _sync_text(
                obj, "window_title", obj.windowTitle, obj.setWindowTitle
            )
        elif isinstance(obj, QDialog):
            _sync_text(
                obj, "window_title", obj.windowTitle, obj.setWindowTitle
            )
        if isinstance(obj, QGroupBox):
            _sync_text(obj, "title", obj.title, obj.setTitle)
        if isinstance(obj, QTabWidget):
            _retranslate_tabs(obj)
        elif isinstance(obj, QTabBar):
            parent_tabs = obj.parent()
            if not isinstance(parent_tabs, QTabWidget):
                _retranslate_tab_bar(obj)
        if isinstance(obj, QAbstractButton):
            _sync_text(obj, "text", obj.text, obj.setText)
        elif isinstance(obj, QLabel):
            _sync_text(obj, "text", obj.text, obj.setText)
        elif isinstance(obj, QLineEdit):
            _sync_text(
                obj,
                "placeholder",
                obj.placeholderText,
                obj.setPlaceholderText,
            )
        elif isinstance(obj, QComboBox):
            _retranslate_combo(obj)
        elif isinstance(obj, QListWidget):
            _retranslate_list(obj)
        elif isinstance(obj, QTextEdit) and obj.property(
            "_i18n_translate_content"
        ):
            _sync_text(
                obj, "content", obj.toPlainText, obj.setPlainText
            )
        retranslate = getattr(obj, "retranslate_language", None)
        if callable(retranslate):
            retranslate()

    for action in root.findChildren(QAction):
        _sync_text(action, "text", action.text, action.setText)
