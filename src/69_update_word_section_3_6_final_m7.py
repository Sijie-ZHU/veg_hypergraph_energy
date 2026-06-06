"""Update Section 3.6 with final M7 EnergyPlus verification results."""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOC_DIR = PROJECT_ROOT.parent / "output" / "doc"
SOURCE_DOC = DOC_DIR / "动态超图植物配置优化_论文框架与方法结果_完整图文更新_最终M7更新_3.5更新.docx"
OUT_DOC = DOC_DIR / "动态超图植物配置优化_论文框架与方法结果_完整图文更新_最终M7更新_3.5_3.6更新.docx"

FIG_VERIFY = PROJECT_ROOT / "outputs" / "figures" / "nature_optimization_verification.png"
FIG_LAYOUTS = PROJECT_ROOT / "outputs" / "figures" / "nature_optimization_verified_layouts.png"
COMPARISON_CSV = PROJECT_ROOT / "outputs" / "tables" / "optimization_representative_prediction_vs_eplus.csv"
KEY_LAYOUTS_CSV = PROJECT_ROOT / "outputs" / "tables" / "optimization_key_verified_layouts.csv"


def set_font(run) -> None:
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")


def set_text(paragraph, text: str, alignment=None) -> None:
    paragraph.clear()
    if alignment is not None:
        paragraph.alignment = alignment
    run = paragraph.add_run(text)
    set_font(run)


def replace_picture(paragraph, image_path: Path, width_cm: float = 16.0) -> None:
    paragraph.clear()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    run.add_picture(str(image_path), width=Cm(width_cm))


def fmt_pct(value: float, signed: bool = True) -> str:
    if signed:
        return f"{value:+.2f}%"
    return f"{value:.2f}%"


def metric_errors(comparison: pd.DataFrame) -> dict[str, tuple[float, float]]:
    unique = comparison.drop_duplicates("layout_id").copy()
    pairs = {
        "冷负荷": ("annual_cooling_kwh_pct_change", "pred_annual_cooling_kwh_pct_change"),
        "采暖负荷": ("annual_heating_kwh_pct_change", "pred_annual_heating_kwh_pct_change"),
        "总 HVAC": ("annual_total_hvac_kwh_pct_change", "pred_annual_total_hvac_kwh_pct_change"),
        "峰值冷负荷": ("peak_cooling_kw_pct_change", "pred_peak_cooling_kw_pct_change"),
    }
    out: dict[str, tuple[float, float]] = {}
    for label, (actual, pred) in pairs.items():
        err = unique[actual] - unique[pred]
        mae = float(err.abs().mean())
        rmse = float((err.pow(2).mean()) ** 0.5)
        out[label] = (mae, rmse)
    return out


def update_table(table, key_layouts: pd.DataFrame) -> None:
    headers = ["方案", "ID", "N", "总 HVAC", "峰值冷负荷", "采暖负荷"]
    role_names = {
        "Total optimum": "全年总能耗最优",
        "Peak optimum": "峰值冷负荷最优",
        "Cost-balanced": "成本平衡方案",
        "Heating-preserving": "采暖保护方案",
        "Low-tree efficient": "少树高效方案",
        "Peak/tree efficient": "单位树削峰高效",
    }

    while len(table.rows) < len(key_layouts) + 1:
        table.add_row()

    for j, text in enumerate(headers):
        set_cell_text(table.cell(0, j), text, bold=True)

    for i, (_, row) in enumerate(key_layouts.iterrows(), start=1):
        values = [
            role_names.get(row["short_role"], row["short_role"]),
            row["layout_id"],
            str(int(row["N_tree"])),
            fmt_pct(float(row["annual_total_hvac_kwh_pct_change"])),
            fmt_pct(float(row["peak_cooling_kw_pct_change"])),
            fmt_pct(float(row["annual_heating_kwh_pct_change"])),
        ]
        for j, text in enumerate(values):
            set_cell_text(table.cell(i, j), text)


def set_cell_text(cell, text: str, bold: bool = False) -> None:
    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run(text)
    run.bold = bold
    set_font(run)


def main() -> None:
    for path in [SOURCE_DOC, FIG_VERIFY, FIG_LAYOUTS, COMPARISON_CSV, KEY_LAYOUTS_CSV]:
        if not path.exists():
            raise FileNotFoundError(path)

    shutil.copy2(SOURCE_DOC, OUT_DOC)
    doc = Document(OUT_DOC)
    comparison = pd.read_csv(COMPARISON_CSV)
    key_layouts = pd.read_csv(KEY_LAYOUTS_CSV)
    errors = metric_errors(comparison)

    unique_count = comparison["layout_id"].nunique()
    role_count = len(comparison)
    avg_runtime = 76.7

    set_text(
        doc.paragraphs[92],
        (
            f"代理优化得到的代表方案必须回到 EnergyPlus 复算。基于最终 M7 候选池，本文选取 {role_count} 个代表角色，"
            f"去重后为 {unique_count} 个唯一布局，并全部完成全年模拟。复算结果显示，代理模型对代表方案的预测误差较小："
            f"冷负荷 MAE 为 {errors['冷负荷'][0]:.3f} 个百分点，采暖负荷 MAE 为 {errors['采暖负荷'][0]:.3f} 个百分点，"
            f"总 HVAC MAE 为 {errors['总 HVAC'][0]:.3f} 个百分点，峰值冷负荷 MAE 为 {errors['峰值冷负荷'][0]:.3f} 个百分点；"
            f"对应 RMSE 分别为 {errors['冷负荷'][1]:.3f}、{errors['采暖负荷'][1]:.3f}、"
            f"{errors['总 HVAC'][1]:.3f} 和 {errors['峰值冷负荷'][1]:.3f} 个百分点。"
            f"这说明最终 M7 的 annual-smoothed ray-traced 动态超图特征不仅能给出较好的平均预测精度，"
            f"也能在优化筛选阶段保持较稳定的排序能力。13 个唯一布局的平均全年模拟时间约为 {avg_runtime:.1f} s，"
            "因此代理模型的主要价值在于把大规模候选池快速缩小为少量需要 EnergyPlus 复算的代表方案。"
        ),
    )
    replace_picture(doc.paragraphs[93], FIG_VERIFY, width_cm=16.0)
    set_text(
        doc.paragraphs[94],
        (
            "图 3-5 最终 M7 代理优化代表方案的 EnergyPlus 复算验证。"
            "a，代理预测值与 EnergyPlus 复算值的对应关系，虚线表示理想一致线；"
            "b，四个目标的 MAE 和 RMSE，误差单位为百分点；"
            "c，复算后的年总 HVAC 变化与峰值冷负荷变化投影，不同颜色表示树木数量，标注点为六类关键布局；"
            "d，六类关键布局在各外围热区中的冷负荷变化。"
            "结果表明，最终 M7 能可靠识别低能耗和低峰值方案，但采暖负荷的预测误差略高，"
            "反映出冬季太阳得热、树冠透射率和热区热惯性之间仍存在更复杂的耦合。"
        ),
    )
    set_text(doc.paragraphs[95], "表 3-1 六类关键布局的 EnergyPlus 复算结果")
    update_table(doc.tables[8], key_layouts)
    set_text(
        doc.paragraphs[97],
        (
            "六类关键布局体现了不同设计目标下的取舍。全年总能耗最优方案 O005225 为 16 棵树布局，"
            "EnergyPlus 复算显示总 HVAC 降低 3.82%，峰值冷负荷降低 4.81%，但采暖负荷增加 12.11%。"
            "峰值冷负荷最优方案 O003807 和成本平衡方案 O003274 均为 12 棵树布局，仍能带来约 3.6%-3.7% 的总 HVAC 降低和约 4.6%-4.7% 的削峰效果，"
            "但采暖惩罚低于 16 棵树方案。采暖保护方案 O001332 仅使用 4 棵树，总 HVAC 和峰值冷负荷降幅较小，"
            "分别为 1.32% 和 1.42%，但采暖负荷增加仅为 3.30%。少树高效方案 O000013 和单位树削峰高效方案 O000366 也均为 4 棵树，"
            "分别实现 2.31% 的总 HVAC 降低和 2.60%-2.94% 的峰值冷负荷降低。"
            "这说明高收益方案通常需要更多树木和更强的东西向遮阳，而成本敏感方案可以通过少量关键树位获得较高的边际收益。"
            "热区结果进一步表明，西向 Z4 和东向 Z2 热区的冷负荷降低最明显，南向和北向热区响应较弱，"
            "因此优化布局并不是均匀增加遮阳，而是优先强化早晚低角度太阳影响显著的立面和角部路径。"
        ),
    )
    replace_picture(doc.paragraphs[98], FIG_LAYOUTS, width_cm=16.0)
    set_text(
        doc.paragraphs[99],
        (
            "图 3-6 六类关键 EnergyPlus 复算布局。"
            "蓝色、绿色、红色、紫色和橙色分别表示南、东、西、北和角部被选中树位，浅灰色小点表示未选候选点。"
            "角部树位在图中单独标识，因为其可能同时影响相邻两个立面。"
            "从布局形态看，全年总能耗最优和峰值冷负荷最优方案更倾向于在东西向及角部形成连续遮阳；"
            "采暖保护和少树高效方案则选择少量关键树位，避免过度遮挡冬季太阳得热。"
        ),
    )

    doc.save(OUT_DOC)

    check = Document(OUT_DOC)
    joined = "\n".join(p.text for p in check.paragraphs)
    table_text = "\n".join(cell.text for table in check.tables for row in table.rows for cell in row.cells)
    if "M8" in joined + table_text or "M9" in joined + table_text:
        raise RuntimeError("Unexpected M8/M9 token found in updated manuscript.")
    print(OUT_DOC)


if __name__ == "__main__":
    main()
