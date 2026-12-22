"""Reviewed analysis_python entry point. Assemble one verified scan from local plot bundles."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt


def label(slide, value, left, top, width, size, bold=False, color="172638"):
    if not isinstance(value, str) or not value.strip() or len(value.splitlines()) != 1:
        raise ValueError("Use a nonempty, single-line slide label.")
    shape = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(0.65))
    paragraph = shape.text_frame.paragraphs[0]
    paragraph.text = value
    paragraph.font.name = "Arial"
    paragraph.font.size = Pt(size)
    paragraph.font.bold = bold
    paragraph.font.color.rgb = RGBColor(*bytes.fromhex(color))


def build(spec, inputs):
    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(40 / 3), Inches(7.5)
    slate = "435568"
    blue = "145D87"
    audit = []

    def page(title):
        slide = deck.slides.add_slide(deck.slide_layouts[6])
        audit.append({"slide": len(audit) + 1, "title": title})
        return slide

    cover = page(spec["title"])
    label(cover, spec["scan"], .56, .78, 12.1, 21, True, blue)
    label(cover, spec["title"], .56, 1.88, 12.1, 38, True)
    label(cover, spec["coverage"], .56, 2.92, 12.1, 24, color=slate)
    label(cover, spec["conditions"], .56, 4.25, 12.1, 15, color=slate)
    label(cover, spec.get("author") or "Name   __________________________", .56, 6, 12, 18)
    for item in spec["pages"]:
        slide = page(item["title"])
        label(slide, item["title"], .48, .26, 12.2, 27, True)
        label(slide, item["subtitle"], .48, .98, 12.2, 15, color=slate)
        if "rows" in item:
            if "figure" in item or not 1 <= len(item["rows"]) <= 4:
                raise ValueError("Use one to four text rows or one figure on each page.")
            for i, (topic, finding, detail) in enumerate(item["rows"]):
                top = 1.82 + i * 1.34
                label(slide, topic, .48, top, 2.68, 16, True, blue)
                label(slide, finding, 3.3, top, 9.42, 16, True)
                label(slide, detail, 3.3, top + .44, 9.42, 14, color=slate)
            continue

        alias, member = item["figure"]
        with ZipFile(inputs[alias]["path"]) as bundle:
            if bundle.namelist().count(member) != 1 or not member.lower().endswith(".png"):
                raise ValueError(f"Expected a unique PNG in {alias} for {member}.")
            png = bundle.read(member)
        if not png.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Invalid figure format.")
        picture = slide.shapes.add_picture(BytesIO(png), 0, 0)
        factor = min(Inches(12.32) / picture.width, Inches(4.82) / picture.height)
        picture.width, picture.height = round(picture.width * factor), round(picture.height * factor)
        picture.left = (deck.slide_width - picture.width) // 2
        picture.top = Inches(1.5) + (Inches(4.82) - picture.height) // 2
        label(slide, item["finding"], .48, 6.48, 12.2, 13.5, True)
        label(slide, item["detail"], .48, 6.88, 12.2, 13, color=slate)
        audit[-1].update(figure=item["figure"], sha256=sha256(png).hexdigest())

    expected = {p["sha256"] for p in audit if "sha256" in p}
    if not expected:
        raise ValueError("The report needs a measured plot.")
    output = BytesIO()
    deck.save(output)
    with ZipFile(output) as archive:
        embedded = {sha256(archive.read(name)).hexdigest() for name in archive.namelist()
                    if name.startswith("ppt/media/")}
        if archive.testzip() or expected != embedded:
            raise ValueError("The saved figures differ from the supplied PNG files.")
    return output.getvalue(), audit


def main(manifest):
    inputs = manifest["inputs"]
    spec = json.loads(Path(inputs["outline"]["path"]).read_text(encoding="utf-8-sig"))
    contents, audit = build(spec, inputs)
    Path("report.pptx").write_bytes(contents)
    Path("slide_index.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
