"""Render the two-page version of the Markdown report in an isolated uv environment."""
from pathlib import Path
import re
import markdown
import pymupdf as fitz
from weasyprint import HTML

folder = Path(__file__).resolve().parent
body = markdown.markdown((folder/"FCSTGNN_GRAPH.md").read_text(),extensions=["tables"])
body = body.replace("<h2>3.",'<h2 class="next">3.')
# Relative project links work in Markdown. Keep portable web links in the PDF.
def portable(m):
    href, caption = m.groups()
    if href.startswith("../upstream/"):
        href = "https://github.com/Frank-Wang-oss/FCSTGNN/blob/93f2387feff4457b17016b33931a7dc6ec757719/" + href[12:]
    if href.endswith("2309.05305v3.pdf"):
        href = "https://arxiv.org/pdf/2309.05305v3"
    return f'<a href="{href}">{caption}</a>' if href.startswith("https://") else caption
body = re.sub(r'<a href="([^"]+)">(.*?)</a>', portable, body)
css = """
@page {
 size: A4; margin: 13mm 16mm 15mm;
 @bottom-center {content:counter(page); font:normal 9pt "DejaVu Sans";color:#445667}
}
body{margin:0;color:#1b3043;font:normal 10pt/1.24 "DejaVu Sans"}
h1,h2,h3{font-weight:bold;line-height:1.16;break-after:avoid}
h1{font-size:17pt;color:#14304a;letter-spacing:-.4pt;margin:0 0 8pt}
h2{font-size:12pt;color:#006359;margin:9pt 0 4pt}
h3{font-size:10.3pt;color:#143c52;margin:7pt 0 3pt}
.next{break-before:page;margin-top:0}
p{margin:0 0 5pt}
code{font:normal .91em "DejaVu Sans Mono";color:#144a6b}
a{color:inherit;text-decoration:none}
table{width:100%;border-collapse:collapse;font-size:.925em;margin:4pt 0 6pt;break-inside:avoid}
th,td{font-weight:normal;padding:2.25pt 4pt;border-bottom:0.6pt solid #c9d8da;white-space:nowrap}
th{background:#143c52;color:white;text-align:left}
h3 + table{table-layout:fixed}
h3 + table th:first-child{width:15%}
h3 + table th:not(:first-child){text-align:right}
tbody tr:nth-child(even){background:#edf5f4}
"""
for size in [10.5,10.25,10,9.75,9.5,9.25,9,8.75]:
    style=css.replace("font:normal 10pt/",f"font:normal {size}pt/")
    html='<html lang="ru"><head><title>Воспроизведение FC-STGNN и анализ компонентов</title><style>'+style+'</style></head><body>'+body+'</body></html>'
    pdf=HTML(string=html).write_pdf()
    doc=fitz.open(stream=pdf,filetype="pdf")
    print("font",size,"pages",len(doc))
    if len(doc)==2:
        for i,p in enumerate(doc):
            sections = (1, 2) if i == 0 else (3, 4, 5, 6)
            for section in sections:
                assert re.search(rf"^{section}\. ", p.get_text(), re.M)
            for block in p.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    for span in line["spans"]:
                        assert span["bbox"][2] < p.rect.width - 30, span
            p.get_pixmap(matrix=fitz.Matrix(1.0,1.0)).save(f"/tmp/fcstgnn_graph_{i+1}.png")
        (folder/"FCSTGNN_GRAPH.pdf").write_bytes(pdf)
        break
else:
    raise ValueError("Text did not fit two A4 pages")
