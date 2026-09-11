"""Render the current square-bar torsion computation flow as a PNG."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


CASE_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = CASE_ROOT / "computation_flow.png"
FONT_REGULAR = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"

WIDTH = 2200
HEIGHT = 1900
BACKGROUND = "#F7F8FA"
INK = "#17212B"
MUTED = "#56616F"
LINE = "#65717E"

PALETTES = {
    "app": ("#E7F0FA", "#2B67A0"),
    "src": ("#E1F3EC", "#19805C"),
    "solver": ("#FFF1D6", "#B66A00"),
    "backend": ("#FCE8E6", "#B93B34"),
    "output": ("#EEE9F8", "#6750A4"),
    "success": ("#E5F4E8", "#2F7D3E"),
    "failure": ("#FBE9E9", "#B42318"),
}


def font(size: int, bold: bool = False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REGULAR, size)


def centered_text(draw, box, text, size=27, color=INK, bold=False, spacing=8):
    x0, y0, x1, y1 = box
    text_font = font(size, bold)
    bounds = draw.multiline_textbbox(
        (0, 0), text, font=text_font, spacing=spacing, align="center")
    width = bounds[2] - bounds[0]
    height = bounds[3] - bounds[1]
    draw.multiline_text(
        ((x0 + x1 - width) / 2, (y0 + y1 - height) / 2 - bounds[1]),
        text,
        font=text_font,
        fill=color,
        spacing=spacing,
        align="center",
    )


def node(draw, box, text, palette="app", size=26, bold=False, radius=14):
    fill, stroke = PALETTES[palette]
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=stroke, width=4)
    centered_text(draw, box, text, size=size, bold=bold)


def decision(draw, center, width, height, text, palette="solver", size=25):
    x, y = center
    points = [(x, y - height / 2), (x + width / 2, y),
              (x, y + height / 2), (x - width / 2, y)]
    fill, stroke = PALETTES[palette]
    draw.polygon(points, fill=fill, outline=stroke, width=4)
    centered_text(
        draw, (x - width / 2, y - height / 2, x + width / 2, y + height / 2),
        text, size=size, bold=True)


def arrow(draw, points, label=None, label_at=None, color=LINE, width=5):
    draw.line(points, fill=color, width=width, joint="curve")
    x0, y0 = points[-2]
    x1, y1 = points[-1]
    dx, dy = x1 - x0, y1 - y0
    length = max((dx * dx + dy * dy) ** 0.5, 1.0)
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    tip = (x1, y1)
    left = (x1 - 18 * ux + 9 * px, y1 - 18 * uy + 9 * py)
    right = (x1 - 18 * ux - 9 * px, y1 - 18 * uy - 9 * py)
    draw.polygon([tip, left, right], fill=color)
    if label and label_at:
        tx, ty = label_at
        label_font = font(23, True)
        bounds = draw.textbbox((0, 0), label, font=label_font)
        pad = 7
        draw.rounded_rectangle(
            (tx - pad, ty - pad, tx + bounds[2] + pad, ty + bounds[3] + pad),
            radius=6, fill=BACKGROUND)
        draw.text((tx, ty), label, font=label_font, fill=color)


def section(draw, box, title, accent):
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, radius=18, fill="#FFFFFF", outline="#D5DAE0", width=3)
    draw.rectangle((x0, y0, x0 + 12, y1), fill=accent)
    draw.text((x0 + 28, y0 + 16), title, font=font(25, True), fill=accent)


def main() -> None:
    image = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(image)

    draw.text((80, 45), "方柱扭转算例：当前计算流程", font=font(48, True), fill=INK)
    draw.text(
        (82, 112),
        "src-only updated Lagrangian · Taichi assembly · PARDISO linear solve",
        font=font(25), fill=MUTED)
    draw.line((80, 158, 2120, 158), fill="#CBD1D8", width=3)

    # Top-level setup.
    node(draw, (80, 205, 340, 305), "命令行参数", "app", 28, True)
    node(draw, (395, 205, 695, 305), "CaseConfig\nmsh 路径与参数校验", "app", 25, True)
    node(draw, (750, 205, 1050, 305), "build_setup", "app", 28, True)
    arrow(draw, [(340, 255), (395, 255)])
    arrow(draw, [(695, 255), (750, 255)])

    section(draw, (80, 350, 2120, 660), "预处理与计算图构建（src）", "#19805C")
    node(draw, (125, 420, 455, 565),
         "read_msh → MeshData\n均匀网格校验\n中心积分 V_I 与 M_I", "src", 23, True)
    node(draw, (510, 420, 840, 565),
         "ComputationalModel\nz_min / z_max\nDirichletCondition", "src", 24, True)
    node(draw, (895, 420, 1225, 565),
         "RKPM3D.evaluate\nφ_I · ∇φ_I · ∇²φ_I\n节点 + 积分点", "src", 24, True)
    node(draw, (1260, 575, 1615, 640),
         "Neo-Hookean（μ · κ）材料响应", "src", 19, True)
    node(draw, (1655, 420, 2075, 565),
         "UL Assembler + Constraints\nTaichi 后端 · RKPM 罚约束\nNonlinearConstraintHandler", "src", 23, True)
    arrow(draw, [(455, 492), (510, 492)])
    arrow(draw, [(840, 492), (895, 492)])
    arrow(draw, [(1225, 492), (1655, 492)])
    arrow(draw, [(1615, 607), (1635, 607), (1635, 540), (1655, 540)])
    arrow(draw, [(900, 305), (900, 350), (290, 350), (290, 420)])

    section(draw, (80, 705, 2120, 1515), "自适应载荷延续与 Newton 内循环", "#B66A00")
    node(draw, (125, 775, 405, 890), "初始化\nu=0, λ=0\n设置 Δλ", "solver", 25, True)
    node(draw, (470, 775, 780, 890), "试算载荷步\nλ_trial = λ + Δλ\n外推初值", "solver", 24, True)
    node(draw, (845, 775, 1175, 890), "Taichi 残量装配\nf_int − f_ext\n+ α C^T (Cu−ū)", "backend", 24, True)
    decision(draw, (1390, 832), 300, 145, "残量\n收敛？", "solver", 24)
    arrow(draw, [(405, 832), (470, 832)])
    arrow(draw, [(780, 832), (845, 832)])
    arrow(draw, [(1175, 832), (1240, 832)])

    node(draw, (1610, 755, 2055, 910),
         "一致切线 K_T\nNIRKPM：Taichi\nNSRKPM/DEV：Taichi 高阶稳定切线",
         "backend", 22, True)
    arrow(draw, [(1540, 832), (1610, 832)], "否", (1552, 792), "#B42318")
    node(draw, (1610, 965, 2055, 1085),
         "约化系统\nK_ff Δu_f = −R_f", "solver", 25, True)
    node(draw, (1225, 965, 1535, 1085),
         "PARDISO\n稀疏直接求解", "backend", 26, True)
    node(draw, (845, 965, 1155, 1085),
         "Armijo 线搜索\nTaichi 试算 · J > 0", "solver", 24, True)
    node(draw, (470, 965, 780, 1085), "更新位移系数\nu ← u + aΔu", "solver", 25, True)
    arrow(draw, [(1832, 910), (1832, 965)])
    arrow(draw, [(1610, 1025), (1535, 1025)])
    arrow(draw, [(1225, 1025), (1155, 1025)])
    arrow(draw, [(845, 1025), (780, 1025)])
    arrow(draw, [(625, 965), (625, 930), (1010, 930), (1010, 890)])

    node(draw, (1225, 1160, 1535, 1275),
         "接受载荷步\n保存 LoadState\n增大下一 Δλ", "success", 23, True)
    decision(draw, (1810, 1218), 300, 140, "λ = 1？", "success", 25)
    arrow(draw, [(1390, 905), (1390, 1160)], "是", (1405, 1020), "#2F7D3E")
    arrow(draw, [(1535, 1218), (1660, 1218)])
    arrow(draw, [(1810, 1288), (1810, 1390), (625, 1390), (625, 890)],
          "否：下一载荷步", (860, 1350), "#B66A00")

    node(draw, (470, 1160, 780, 1275),
         "拒绝载荷步\nΔλ ← Δλ / 2", "failure", 25, True)
    decision(draw, (280, 1218), 280, 135, "低于\n最小增量？", "failure", 23)
    arrow(draw, [(1000, 1085), (1000, 1218), (780, 1218)],
          "线搜索/求解失败", (805, 1175), "#B42318")
    arrow(draw, [(470, 1218), (420, 1218)])
    arrow(draw, [(280, 1150), (280, 930), (625, 930), (625, 890)],
          "否：重试", (300, 925), "#B66A00")
    node(draw, (125, 1350, 435, 1450), "终止并报告\n不收敛", "failure", 25, True)
    arrow(draw, [(280, 1285), (280, 1350)], "是", (300, 1300), "#B42318")

    node(draw, (830, 1585, 1210, 1715),
         "recover_state\n恢复 u / F / J / σ / p / W", "output", 25, True)
    node(draw, (1320, 1585, 2075, 1740),
         "save_case_result\nfields.npz · summary.json · CSV\nVTU/PVD 时序 · PNG 云图", "output", 25, True)
    arrow(draw, [(1960, 1218), (2100, 1218), (2100, 1550), (1020, 1550), (1020, 1585)],
          "是", (2060, 1270), "#2F7D3E")
    arrow(draw, [(1210, 1650), (1320, 1650)])

    draw.text((82, 1815),
              "活动路径：src-only   |   非正 Jacobian 会被拒绝并触发线搜索/缩步",
              font=font(24), fill=MUTED)
    draw.text((1845, 1815), "2026-09-05", font=font(22), fill=MUTED)

    image.save(OUTPUT, dpi=(180, 180))
    print(OUTPUT)


if __name__ == "__main__":
    main()
