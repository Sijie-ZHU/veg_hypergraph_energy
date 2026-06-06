"""Update the manuscript DOCX with surrogate-model methods and results."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
DOCX_PATH = WORKSPACE_ROOT / "output" / "doc" / "动态超图植物配置优化_论文框架与方法初稿.docx"
FIG_PATH = PROJECT_ROOT / "outputs" / "figures" / "nature_surrogate_combined_comparison.png"


METHOD_PARAGRAPHS = {
    "为验证动态超图表达的价值，研究设置四类代理模型输入。": (
        "为验证动态超图表达的价值，本文在相同 LightGBM 回归器下比较八类输入表达。"
        "M0 为传统布局特征，包括树木数量、方位计数和近远距离计数；"
        "M1 为几何增强布局特征，在 M0 基础上加入角点数量、树群重心、分散度、方位熵、距离熵和潜在遮阳指数；"
        "M2 为固定候选点编码，用 44 个候选树位的 0/1 变量表示布局；"
        "M3 为静态超图特征，聚合 tree-window/facade-zone 关系但不区分时间；"
        "M4 为动态超图特征，按立面、热区和季节时段聚合 tree-window/facade-zone-time 权重；"
        "M5 和 M6 分别为传统特征与静态超图、动态超图的组合；"
        "M7 为几何增强特征与动态超图特征的组合，是本文最终推荐的代理模型输入表达。"
    ),
    "为保证对比公平，四类模型均采用相同学习器。": (
        "为保证对比公平，所有模型均采用相同的 LightGBM 回归器和相同的数据划分。"
        "主训练与测试使用 504 个分层随机布局。每个树木数量、方位模式和距离模式组合包含 6 个重复，"
        "因此采用固定的 4/1/1 拆分策略：336 个样本用于训练，84 个样本用于验证，84 个样本用于测试。"
        "36 个典型方案不参与训练，作为外部机制解释样本。模型分别预测年冷负荷变化、年采暖负荷变化、总 HVAC 负荷变化和峰值冷负荷变化。"
    ),
    "模型性能采用 MAE、RMSE、R2、MAPE、Spearman 排序相关系数和 Top-k ranking accuracy 评价。": (
        "模型性能从预测精度和优化可用性两个方面评价。预测精度采用 MAE、RMSE 和 R2。"
        "优化可用性采用 Spearman 排序相关系数、Top-10 overlap、Pareto precision、Pareto recall、Pareto F1 和 predicted-best regret。"
        "其中 Top-10 overlap 表示代理模型预测排名前 10 的方案与 EnergyPlus 真实排名前 10 的方案的重合比例。"
        "Pareto 一致性基于总 HVAC 负荷变化、峰值冷负荷变化和采暖负荷变化三个最小化目标计算。"
        "此外，本文绘制学习曲线以评估样本效率。学习曲线固定测试集不变，并从训练集中抽取 42、84、168、252 和 336 个样本，"
        "每个样本规模重复 10 次。"
    ),
}


MODEL_TABLE = [
    ["模型", "输入特征", "作用"],
    ["M0 Conventional", "树木数量、方位计数、近远距离计数", "传统布局特征主基线"],
    ["M1 Geometry", "M0 + 角点、树群重心、分散度、熵和潜在遮阳指数", "检验几何增强布局描述的价值"],
    ["M2 Position vector", "44 个候选树位的 0/1 编码", "固定候选点强基线"],
    ["M3 Static HG", "按 tree-window/facade-zone 聚合的静态超图权重", "检验高阶关系结构的价值"],
    ["M4 Dynamic HG", "按 tree-window/facade-zone-time 聚合的动态超图权重", "检验季节和时段动态关系的价值"],
    ["M5 Conv. + static HG", "M0 + M3", "检验传统特征与静态超图的组合效果"],
    ["M6 Conv. + dynamic HG", "M0 + M4", "检验传统特征与动态超图的组合效果"],
    ["M7 Geom. + dynamic HG", "M1 + M4", "最终推荐模型，兼顾几何描述和动态遮阳关系"],
]


RESULT_BLOCKS = [
    ("3 结果与讨论", "Heading 1"),
    ("3.1 代理模型比较设置", "Heading 2"),
    (
        "本节比较不同输入表达对代理模型性能的影响。所有模型均使用 LightGBM，学习器参数、训练集、验证集和测试集保持一致。"
        "因此，模型间差异主要来自输入特征表达，而不是算法差异。M0 代表常规布局描述方法，M2 代表固定候选点编码强基线，"
        "M3 和 M4 用于比较静态超图与动态超图，M7 则将几何增强特征与动态超图特征结合。图 3-1 汇总了预测误差、预测散点、"
        "优化排序一致性、Pareto 一致性和学习曲线结果。",
        "Normal",
    ),
    ("3.2 预测精度比较", "Heading 2"),
    (
        "从图 3-1a 可以看出，M7 在四个预测目标上均取得最低 RMSE。对于年冷负荷、年采暖负荷、总 HVAC 负荷和峰值冷负荷，"
        "M7 的测试集 RMSE 分别为 0.099、0.472、0.093 和 0.190 个百分点。相比 M0 传统布局特征，误差分别降低 49.0%、"
        "57.0%、48.6% 和 47.8%。这说明树木数量、方位和距离等常规变量可以解释一部分能耗差异，但不足以表达树木对不同窗墙、"
        "热区和季节时段的差异化影响。",
        "Normal",
    ),
    (
        "动态超图特征带来的增益也体现在组合模型中。将动态超图加入传统布局特征后，M6 的总 HVAC RMSE 由 M0 的 0.180 "
        "降至 0.109。M4 单独使用动态超图 summary 时，总 HVAC RMSE 为 0.119，也明显优于 M0。"
        "这表明 tree-window/facade-zone-time 关系不是简单重复树木数量或方位信息，而是提供了额外的物理解释变量。",
        "Normal",
    ),
    (
        "图 3-1b 进一步展示了 Total HVAC 的预测散点。M0 的散点偏离 1:1 线更明显，RMSE 为 0.180，R2 为 0.938。"
        "M4 和 M7 的散点更加贴近 1:1 线，其中 M7 的 RMSE 降至 0.093，R2 提高至 0.983。"
        "这说明几何增强动态超图代理模型能够较稳定地重建 EnergyPlus 模拟得到的总 HVAC 负荷变化。",
        "Normal",
    ),
    ("3.3 优化排序与 Pareto 一致性", "Heading 2"),
    (
        "仅有较低预测误差并不一定意味着模型适合优化。因此，本文进一步评价模型对高性能布局的排序识别能力。"
        "图 3-1c 显示，多个模型在 Total HVAC 和峰值冷负荷的 Top-10 overlap 上都达到 0.8-0.9。"
        "这说明在当前固定候选点体系下，识别前 10 个高性能方案相对容易，传统特征、几何特征和动态超图特征均能捕捉到一部分主导规律。",
        "Normal",
    ),
    (
        "Pareto 集合识别结果见图 3-1d。M2 固定候选点编码的 Pareto F1 最高，为 0.824。"
        "这一结果并不意外，因为 M2 直接使用 44 个固定点位的 0/1 编码，容易学习当前候选点系统中的经验性位置规律。"
        "但该编码缺乏明确物理含义，一旦候选点数量、窗户分布或建筑尺寸发生变化，点位编号本身难以迁移。"
        "相比之下，M4、M6 和 M7 的 Pareto F1 分别为 0.722、0.727 和 0.710，均明显高于 M0 的 0.500。"
        "这说明动态超图特征在保持较好优化筛选能力的同时，提供了更清晰的物理解释路径。",
        "Normal",
    ),
    ("3.4 学习曲线与样本效率", "Heading 2"),
    (
        "图 3-1e 和图 3-1f 给出了学习曲线。训练样本较少时，动态超图相关模型表现更稳。"
        "当训练样本数仅为 42 时，在 Total HVAC 预测中，M6 和 M7 的 RMSE 分别为 0.197 和 0.202，"
        "低于 M0 的 0.239，也远低于 M2 的 0.395。在峰值冷负荷预测中，M6 和 M7 的 RMSE 分别为 0.307 和 0.317，"
        "同样低于 M0 和 M2。",
        "Normal",
    ),
    (
        "随着训练样本增加，M7 的优势更加稳定。当训练样本数达到 336 时，M7 在 Total HVAC 和峰值冷负荷上的 RMSE 分别为 "
        "0.094 和 0.189，均为所有比较模型中的最低值。该结果说明动态超图特征不仅提高了最终预测精度，也提高了数据利用效率。"
        "对于 EnergyPlus 批量模拟成本较高的研究任务，这一点尤其重要。",
        "Normal",
    ),
    ("3.5 小结", "Heading 2"),
    (
        "综合来看，M7 几何增强动态超图代理模型在预测精度上表现最好，并在排序和 Pareto 识别方面保持竞争力。"
        "M2 固定候选点编码在 Pareto 一致性上最高，但其优势主要来自对当前固定点位体系的记忆能力。"
        "因此，本文不将 M2 作为核心方法，而将其作为强基线。动态超图模型的主要价值在于：它能显式表达树木、窗墙、热区和时间之间的高阶关系，"
        "能够解释夏季遮阳收益和冬季采暖惩罚的来源，并且比传统布局特征具有更好的预测精度和样本效率。",
        "Normal",
    ),
]


def set_cell_text(cell, text: str) -> None:
    cell.text = text
    for paragraph in cell.paragraphs:
        for run in paragraph.runs:
            run.font.name = "宋体"
            run.font.size = None


def replace_methods(doc: Document) -> None:
    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        for prefix, replacement in METHOD_PARAGRAPHS.items():
            if text.startswith(prefix):
                paragraph.text = replacement


def update_model_table(doc: Document) -> None:
    table = None
    for candidate in doc.tables:
        if candidate.rows and candidate.rows[0].cells[0].text.strip() == "模型" and "输入特征" in candidate.rows[0].cells[1].text:
            table = candidate
            break
    if table is None:
        raise RuntimeError("Cannot find model comparison table.")
    while len(table.rows) < len(MODEL_TABLE):
        table.add_row()
    for r, row in enumerate(MODEL_TABLE):
        for c, value in enumerate(row):
            set_cell_text(table.rows[r].cells[c], value)


def insert_results(doc: Document) -> None:
    marker = None
    for paragraph in doc.paragraphs:
        if paragraph.text.strip().startswith("三、后续写作与实施提醒"):
            marker = paragraph
            break
    if marker is None:
        raise RuntimeError("Cannot find insertion marker.")

    marker.text = "四、后续写作与实施提醒"

    for idx, (text, style) in enumerate(RESULT_BLOCKS):
        marker.insert_paragraph_before(text, style=style)
        if idx == 2:
            image_para = marker.insert_paragraph_before("", style="Normal")
            image_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            image_para.add_run().add_picture(str(FIG_PATH), width=Cm(15.8))

            caption = marker.insert_paragraph_before(
                "图 3-1 代理模型比较结果。a，八类输入表达在四个预测目标上的测试集 RMSE，颜色表示相对 M0 的误差比例；"
                "b，Total HVAC 变化的 EnergyPlus 真实值与代理模型预测值对比；"
                "c，Total HVAC 和峰值冷负荷的 Top-10 排序一致性；"
                "d，基于 Total HVAC、峰值冷负荷和采暖负荷的 Pareto 集合一致性；"
                "e-f，不同训练样本规模下的学习曲线。M0-M7 的含义见 2.9 节模型定义表。",
                style="Normal",
            )
            caption.alignment = WD_ALIGN_PARAGRAPH.CENTER


def main() -> None:
    if not DOCX_PATH.exists():
        raise FileNotFoundError(DOCX_PATH)
    if not FIG_PATH.exists():
        raise FileNotFoundError(FIG_PATH)
    doc = Document(DOCX_PATH)
    replace_methods(doc)
    update_model_table(doc)
    insert_results(doc)
    doc.save(DOCX_PATH)
    print(f"Updated {DOCX_PATH}")


if __name__ == "__main__":
    main()
