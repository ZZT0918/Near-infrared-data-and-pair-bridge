"""帮助对话框"""
from PySide6.QtWidgets import QDialog, QVBoxLayout, QTextEdit, QPushButton
from PySide6.QtCore import Qt
from gui.i18n import LANGUAGE_EN, current_language


class HelpDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("帮助")
        self.setMinimumSize(500, 400)
        
        layout = QVBoxLayout(self)
        self.text = QTextEdit()
        self.text.setReadOnly(True)
        layout.addWidget(self.text)

        btn = QPushButton("关闭")
        btn.clicked.connect(self.accept)
        layout.addWidget(btn, alignment=Qt.AlignCenter)
        self.retranslate_language()

    def retranslate_language(self):
        if current_language() == LANGUAGE_EN:
            self.text.setHtml("""
            <h3>Usage Guide</h3>
            <p><b>Data Extraction:</b> Select a folder containing
            .hdr+.spe files, configure the parameters, and run extraction.</p>
            <p><b>Model Training:</b> Load extracted Excel/CSV tables and
            choose method combinations for training.</p>
            <p><b>Data Calibration:</b> Load source and target domain data,
            then search for the best transfer method.</p>
            <p><b>Calibration Pack:</b> Train an independent instrument
            calibration pack and send it to Model Prediction.</p>
            <p><b>Model Prediction:</b> View results, review and revise
            samples, or quickly predict an entire folder.</p>
            <p><b>Projects and Queue:</b> The toolbar can save .hsproj
            projects, open the workflow guide, manage model snapshots, and
            add the current page configuration to a background task queue.</p>
            <p><b>Reports:</b> After prediction, export Excel/CSV or generate
            an HTML report containing explanations, conditions, probabilities,
            and low-confidence records.</p>
            <hr>
            <p>All outputs are saved in their corresponding subfolders under
            the outputs/ directory.</p>
            """)
            return
        self.text.setHtml("""
        <h3>使用说明</h3>
        <p><b>数据提取:</b> 选择包含.hdr+.spe文件的目录，设置参数后执行提取。</p>
        <p><b>模型训练:</b> 加载提取结果Excel/CSV，选择方法组合进行训练。</p>
        <p><b>数据校正:</b> 加载源域和目标域数据，搜索最佳迁移方法。</p>
        <p><b>训练校正包:</b> 训练独立仪器校正包并发送到模型判断页。</p>
        <p><b>模型判断:</b> 查看结果、审阅修订，或快速判断整个文件夹。</p>
        <p><b>项目与队列:</b> 工具栏可保存 .hsproj 项目、打开流程向导、
        管理模型快照，并将当前页面配置加入后台任务队列。</p>
        <p><b>结果报告:</b> 模型判断完成后可导出 Excel/CSV，或生成包含
        结果解释、条件、概率和低置信度记录的 HTML 分析报告。</p>
        <hr>
        <p>所有输出保存在outputs/目录下的对应子目录中。</p>
        """)
