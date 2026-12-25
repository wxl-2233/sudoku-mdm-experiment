# -*- coding: utf-8 -*-
"""将 paper/main.md 转换为 paper/main.docx。

支持 Markdown 子集：# / ## / ### 标题、普通段落（**加粗**）、
管道表格、![图注](路径) 图片（居中嵌入）、``` 代码块（等宽字体）、
- 无序列表。公式以原始 LaTeX 文本保留（课程论文可后续手动替换）。
"""
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "paper" / "main.md"
OUT = ROOT / "paper" / "main.docx"


def set_run_font(run, size=None, bold=None, mono=False):
    run.font.name = "Consolas" if mono else "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"),
                                "微软雅黑" if not mono else "Consolas")
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold


def add_rich_text(para, text, size=None, base_bold=False):
    """按 **bold** 切分富文本。"""
    for i, seg in enumerate(re.split(r"\*\*", text)):
        if not seg:
            continue
        run = para.add_run(seg)
        set_run_font(run, size=size, bold=base_bold or (i % 2 == 1))


def add_table(doc, rows):
    """rows: list of list[str]，首行为表头。"""
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    for ri, row in enumerate(rows):
        for ci, cell_text in enumerate(row):
            cell = t.cell(ri, ci)
            cell.text = ""
            para = cell.paragraphs[0]
            add_rich_text(para, cell_text.strip(), size=9,
                          base_bold=(ri == 0))
            if ri == 0:
                para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph()


def parse_table(lines, i):
    rows = []
    while i < len(lines) and lines[i].strip().startswith("|"):
        line = lines[i].strip()
        cells = [c.strip() for c in line.strip("|").split("|")]
        if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
            rows.append(cells)
        i += 1
    return rows, i


def main():
    text = SRC.read_text(encoding="utf-8")
    lines = text.split("\n")
    doc = Document()
    style = doc.styles["Normal"]
    style.font.size = Pt(10.5)

    i = 0
    in_code = False
    code_buf = []
    while i < len(lines):
        line = lines[i]

        if line.strip().startswith("```"):
            if in_code:
                para = doc.add_paragraph()
                para.paragraph_format.left_indent = Cm(0.75)
                for cl in code_buf:
                    run = para.add_run(cl + "\n")
                    set_run_font(run, size=8.5, mono=True)
                code_buf = []
                in_code = False
            else:
                in_code = True
            i += 1
            continue
        if in_code:
            code_buf.append(line)
            i += 1
            continue

        stripped = line.strip()
        if not stripped:
            i += 1
            continue

        m = re.match(r"^!\[(.*?)\]\((.*?)\)$", stripped)
        if m:
            caption, path = m.group(1), m.group(2)
            img = ROOT / "paper" / path
            if img.exists():
                para = doc.add_paragraph()
                para.alignment = WD_ALIGN_PARAGRAPH.CENTER
                para.add_run().add_picture(str(img), width=Cm(14.5))
            cap = doc.add_paragraph()
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_rich_text(cap, caption, size=9, base_bold=True)
            i += 1
            continue

        if stripped.startswith("|"):
            rows, i = parse_table(lines, i)
            add_table(doc, rows)
            continue

        if stripped.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_rich_text(p, stripped[2:], size=15, base_bold=True)
        elif stripped.startswith("## "):
            doc.add_heading(stripped[3:], level=1)
            for r in doc.paragraphs[-1].runs:
                set_run_font(r, size=13, bold=True)
        elif stripped.startswith("### "):
            doc.add_heading(stripped[4:], level=2)
            for r in doc.paragraphs[-1].runs:
                set_run_font(r, size=11.5, bold=True)
        elif stripped.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            add_rich_text(p, stripped[2:], size=10.5)
        else:
            p = doc.add_paragraph()
            p.paragraph_format.first_line_indent = Pt(21)
            add_rich_text(p, stripped, size=10.5)
        i += 1

    doc.save(str(OUT))
    print(f"[完成] {OUT}")


if __name__ == "__main__":
    main()
