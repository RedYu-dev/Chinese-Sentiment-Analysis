"""将技术报告 Markdown 导出为 Word (.docx)，便于在此基础上修改。

用法：
    python -m scripts.export_report_docx
"""
import os
import re
import sys

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MD_PATH = os.path.join(ROOT, "reports", "technical_report.md")
DOCX_PATH = os.path.join(ROOT, "reports", "中文文本情感分类技术报告.docx")

CN_FONT = "微软雅黑"
MONO_FONT = "Consolas"
BODY_SIZE = Pt(10.5)
ACCENT = RGBColor(0x1A, 0x3D, 0x5C)

INLINE_RE = re.compile(r"(\*\*.+?\*\*|`[^`]+`|https?://[^\s]+)")


def add_hyperlink(paragraph, url, text):
    """在段落中插入真正的可点击超链接"""
    from docx.opc.constants import RELATIONSHIP_TYPE as RT

    r_id = paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)

    run = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    rFonts = OxmlElement("w:rFonts")
    rFonts.set(qn("w:eastAsia"), CN_FONT)
    rPr.append(rFonts)
    rPr.append(color)
    rPr.append(underline)
    run.append(rPr)

    t = OxmlElement("w:t")
    t.text = text
    run.append(t)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)


def set_cn_font(run, name=CN_FONT, size=None, bold=None, color=None):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    if size is not None:
        run.font.size = size
    if bold is not None:
        run.bold = bold
    if color is not None:
        run.font.color.rgb = color


def add_inline(paragraph, text, size=BODY_SIZE):
    """解析 **加粗**、`行内代码` 与 URL（URL 生成可点击超链接）"""
    for part in INLINE_RE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(part[2:-2])
            set_cn_font(run, size=size, bold=True)
        elif part.startswith("`") and part.endswith("`"):
            run = paragraph.add_run(part[1:-1])
            set_cn_font(run, name=MONO_FONT, size=Pt(9.5), color=RGBColor(0xB5, 0x31, 0x4A))
        elif part.startswith(("http://", "https://")):
            url = part.rstrip("，。；：、）)")
            add_hyperlink(paragraph, url, url)
            if url != part:
                run = paragraph.add_run(part[len(url):])
                set_cn_font(run, size=size)
        else:
            run = paragraph.add_run(part)
            set_cn_font(run, size=size)


def add_heading(doc, text, level):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt({1: 0, 2: 14, 3: 10, 4: 8}[level])
    p.paragraph_format.space_after = Pt({1: 8, 2: 6, 3: 4, 4: 4}[level])
    if level == 1:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    size = {1: Pt(20), 2: Pt(15), 3: Pt(12.5), 4: Pt(11.5)}[level]
    set_cn_font(run, size=size, bold=True, color=ACCENT)
    if level == 1:
        # 标题下加一条蓝色分隔线
        pPr = p._p.get_or_add_pPr()
        borders = OxmlElement("w:pBdr")
        bottom = OxmlElement("w:bottom")
        bottom.set(qn("w:val"), "single")
        bottom.set(qn("w:sz"), "12")
        bottom.set(qn("w:color"), "2C5F8A")
        borders.append(bottom)
        pPr.append(borders)


def add_table(doc, rows):
    if not rows:
        return
    ncols = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=ncols)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for i, row in enumerate(rows):
        for j in range(ncols):
            cell = table.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            text = row[j] if j < len(row) else ""
            run = p.add_run(text.replace("**", ""))
            set_cn_font(run, size=Pt(9.5), bold=(i == 0))
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_code_block(doc, lines):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.4)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    shading = OxmlElement("w:shd")
    shading.set(qn("w:val"), "clear")
    shading.set(qn("w:fill"), "F6F8FA")
    p._p.get_or_add_pPr().append(shading)
    for k, line in enumerate(lines):
        run = p.add_run(line)
        set_cn_font(run, name=MONO_FONT, size=Pt(9))
        if k < len(lines) - 1:
            run.add_break()


def add_image(doc, alt, path, base_dir):
    abs_path = os.path.normpath(os.path.join(base_dir, path))
    if not os.path.exists(abs_path):
        print(f"  [跳过] 图片不存在: {abs_path}")
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(abs_path, width=Cm(15))
    if alt:
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = cap.add_run(alt)
        set_cn_font(run, size=Pt(9), color=RGBColor(0x55, 0x60, 0x6B))


def add_page_number(section):
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.text = "PAGE"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instr)
    run._r.append(end)


def build(md_path=MD_PATH, docx_path=DOCX_PATH):
    base_dir = os.path.dirname(md_path)
    with open(md_path, encoding="utf-8") as f:
        lines = f.read().splitlines()

    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(2.2)
    section.right_margin = Cm(2.2)
    add_page_number(section)

    # 正文默认样式
    normal = doc.styles["Normal"]
    normal.font.name = CN_FONT
    normal.font.size = BODY_SIZE
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), CN_FONT)

    table_rows = []
    code_lines = []
    in_code = False

    def flush_table():
        nonlocal table_rows
        if table_rows:
            add_table(doc, table_rows)
            table_rows = []

    for raw in lines:
        line = raw.rstrip()

        # 代码块
        if line.strip().startswith("```"):
            if in_code:
                add_code_block(doc, code_lines)
                code_lines = []
                in_code = False
            else:
                flush_table()
                in_code = True
            continue
        if in_code:
            code_lines.append(raw)
            continue

        stripped = line.strip()

        # 表格
        if stripped.startswith("|"):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            # 跳过分隔行 |---|---|
            if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                continue
            table_rows.append(cells)
            continue
        else:
            flush_table()

        # 空行
        if not stripped:
            continue

        # 分割线
        if stripped in ("---", "***", "___"):
            continue

        # 标题
        m = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m:
            add_heading(doc, m.group(2).strip(), len(m.group(1)))
            continue

        # 图片
        m = re.match(r"^!\[(.*?)\]\((.*?)\)$", stripped)
        if m:
            add_image(doc, m.group(1), m.group(2), base_dir)
            continue

        # 引用
        if stripped.startswith(">"):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.8)
            add_inline(p, stripped.lstrip("> ").strip())
            continue

        # 无序列表
        if re.match(r"^[-*]\s+", stripped):
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.space_after = Pt(2)
            add_inline(p, re.sub(r"^[-*]\s+", "", stripped))
            continue

        # 有序列表
        if re.match(r"^\d+\.\s+", stripped):
            p = doc.add_paragraph(style="List Number")
            p.paragraph_format.space_after = Pt(2)
            add_inline(p, re.sub(r"^\d+\.\s+", "", stripped))
            continue

        # 普通段落
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.4
        add_inline(p, stripped)

    flush_table()
    if in_code and code_lines:
        add_code_block(doc, code_lines)

    doc.save(docx_path)
    size_kb = os.path.getsize(docx_path) / 1024
    print(f"Word 已导出: {docx_path} ({size_kb:.0f} KB)")


def main() -> None:
    # 可选参数: 第一个为 md 文件名（reports 下），第二个为输出 docx 文件名
    md_path, docx_path = MD_PATH, DOCX_PATH
    if len(sys.argv) > 1:
        arg = sys.argv[1]
        md_path = arg if os.path.isabs(arg) else os.path.join(ROOT, "reports", arg)
        if len(sys.argv) > 2:
            docx_path = os.path.join(ROOT, "reports", sys.argv[2])
        else:
            docx_path = os.path.join(ROOT, "reports", os.path.splitext(os.path.basename(md_path))[0] + ".docx")

    if not os.path.exists(md_path):
        sys.exit(f"未找到报告文件: {md_path}")
    build(md_path, docx_path)


if __name__ == "__main__":
    main()
