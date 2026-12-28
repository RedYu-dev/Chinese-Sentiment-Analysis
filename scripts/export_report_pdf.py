"""将技术报告 Markdown 导出为 PDF：先转 HTML，再用系统 Edge 无头打印。

用法：
    python -m scripts.export_report_pdf
"""
import os
import subprocess
import sys

import markdown

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MD_PATH = os.path.join(ROOT, "reports", "technical_report.md")
HTML_PATH = os.path.join(ROOT, "reports", "technical_report.html")
PDF_PATH = os.path.join(ROOT, "reports", "中文文本情感分类技术报告.pdf")

CSS = """
@page { size: A4; margin: 18mm 16mm 20mm 16mm; }
* { box-sizing: border-box; }
body {
  font-family: "Microsoft YaHei", "PingFang SC", "SimSun", sans-serif;
  font-size: 10.5pt; line-height: 1.75; color: #1f2933; margin: 0;
}
h1 {
  font-size: 20pt; text-align: center; margin: 0 0 6mm 0;
  padding-bottom: 4mm; border-bottom: 2px solid #2c5f8a; color: #1a3d5c;
  page-break-after: avoid;
}
h2 {
  font-size: 14.5pt; color: #1a3d5c; margin: 8mm 0 3mm 0;
  padding-left: 3mm; border-left: 4px solid #2c5f8a;
  page-break-after: avoid;
}
h3 { font-size: 12pt; color: #2c5f8a; margin: 5mm 0 2mm 0; page-break-after: avoid; }
h4 { font-size: 11pt; margin: 4mm 0 2mm 0; page-break-after: avoid; }
p { margin: 2mm 0; text-align: justify; }
ul, ol { margin: 2mm 0; padding-left: 7mm; }
li { margin: 1mm 0; }
strong { color: #12324a; }
hr { border: none; border-top: 1px solid #d5dde3; margin: 6mm 0; }
table {
  border-collapse: collapse; width: 100%; margin: 3mm 0 4mm 0;
  font-size: 9.5pt; page-break-inside: avoid;
}
th, td { border: 1px solid #c3ced8; padding: 1.6mm 2.2mm; text-align: center; }
th { background: #eaf1f7; color: #1a3d5c; font-weight: 600; }
tr:nth-child(even) td { background: #f7fafc; }
img { max-width: 100%; display: block; margin: 3mm auto; page-break-inside: avoid; }
code {
  font-family: Consolas, "Courier New", monospace; font-size: 9.2pt;
  background: #f1f4f7; padding: 0.4mm 1.2mm; border-radius: 2px; color: #b5314a;
}
pre {
  background: #f6f8fa; border: 1px solid #dde4ea; border-radius: 3px;
  padding: 3mm 4mm; overflow-x: auto; page-break-inside: avoid;
}
pre code { background: none; padding: 0; color: #24313d; }
blockquote {
  margin: 3mm 0; padding: 2mm 4mm; border-left: 3px solid #9db9cf;
  background: #f4f8fb; color: #3c4a57;
}
h2, h3 { page-break-inside: avoid; }
"""


def find_edge() -> str:
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return ""


def main() -> None:
    # 可选参数: 第一个为 md 文件名（reports 下），第二个为输出 PDF 文件名
    md_path, html_path, pdf_path = MD_PATH, HTML_PATH, PDF_PATH
    if len(sys.argv) > 1:
        arg = sys.argv[1]
        md_path = arg if os.path.isabs(arg) else os.path.join(ROOT, "reports", arg)
        stem = os.path.splitext(os.path.basename(md_path))[0]
        html_path = os.path.join(os.path.dirname(md_path), stem + ".html")
        pdf_path = (
            os.path.join(ROOT, "reports", sys.argv[2])
            if len(sys.argv) > 2
            else md_path[:-3] + ".pdf"
        )

    if not os.path.exists(md_path):
        sys.exit(f"未找到报告文件: {md_path}")

    with open(md_path, encoding="utf-8") as f:
        md_text = f.read()

    body = markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code", "toc", "sane_lists"],
    )
    html = (
        "<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>"
        "<title>中文文本情感分类技术报告</title>"
        f"<style>{CSS}</style></head><body>{body}</body></html>"
    )
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[1/2] HTML 已生成: {html_path}")

    edge = find_edge()
    if not edge:
        sys.exit("未找到 Microsoft Edge，请手动用浏览器打印")

    uri = "file:///" + html_path.replace("\\", "/")
    cmd = [
        edge,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        uri,
    ]
    subprocess.run(cmd, check=True, timeout=180)

    size_kb = os.path.getsize(pdf_path) / 1024
    print(f"[2/2] PDF 已导出: {pdf_path} ({size_kb:.0f} KB)")


if __name__ == "__main__":
    main()
