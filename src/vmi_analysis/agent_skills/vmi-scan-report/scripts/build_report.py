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


def add_table(slide, rows, widths=None):
    """Render a header and one page of preformatted values as an editable table."""
    if (not isinstance(rows, list) or not 2 <= len(rows) <= 13
            or not all(isinstance(row, list) for row in rows)
            or not 2 <= len(rows[0]) <= 8
            or any(len(row) != len(rows[0]) for row in rows)
            or any(not isinstance(text, str) or "\n" in text or "\r" in text
                   for row in rows for text in row)):
        raise ValueError("Use a rectangular table of short strings with a header and up to 12 data rows.")
    columns = len(rows[0])
    if widths is None:
        widths = [1] * columns
    if (len(widths) != columns
            or any(not isinstance(w, (int, float)) or not 0 < w < float("inf") for w in widths)):
        raise ValueError("Supply a positive relative width for each column.")
    height = min(4.72, len(rows) * .61)
    table = slide.shapes.add_table(
        len(rows), columns, Inches(.50), Inches(1.56), Inches(12.32), Inches(height)
    ).table
    for j, width in enumerate(widths):
        table.columns[j].width = Inches(12.32 * width / sum(widths))
    for i, row in enumerate(rows):
        for j, text in enumerate(row):
            cell = table.cell(i, j)
            cell.text = text
            cell.margin_top = cell.margin_bottom = Pt(2)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor.from_string(
                "116964" if i == 0 else ("EFF5F6" if i % 2 else "FFFFFF")
            )
            font = cell.text_frame.paragraphs[0].font
            font.name = "Arial"
            font.size = Pt(13 if len(rows) > 9 or columns > 5 else 16)
            font.bold = i == 0 or j == 0
            font.color.rgb = RGBColor.from_string("FFFFFF" if i == 0 else "172638")


def build(spec, inputs):
    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(40 / 3), Inches(7.5)
    slate = "435568"
    blue = "145D87"
    audit = []

    def page(title, item):
        slide = deck.slides.add_slide(deck.slide_layouts[6])
        audit.append({"slide": len(audit) + 1, "title": title})
        if "notes" in item:
            notes = item["notes"]
            if not isinstance(notes, str) or not notes.strip():
                raise ValueError("Use a nonempty string for speaker notes.")
            slide.notes_slide.notes_text_frame.text = notes
        if "source" in item:
            audit[-1]["source"] = item["source"]
        return slide

    cover = page(spec["title"], spec)
    label(cover, spec["scan"], .56, .78, 12.1, 21, True, blue)
    label(cover, spec["title"], .56, 1.88, 12.1, 38, True)
    label(cover, spec["coverage"], .56, 2.92, 12.1, 24, color=slate)
    label(cover, spec["conditions"], .56, 4.25, 12.1, 15, color=slate)
    label(cover, spec.get("author") or "Name   __________________________", .56, 6, 12, 18)
    for item in spec["pages"]:
        if sum(key in item for key in ("rows", "table", "figure")) != 1:
            raise ValueError("Choose exactly one of rows, table or figure per page.")
        slide = page(item["title"], item)
        label(slide, item["title"], .48, .26, 12.2, 27, True)
        label(slide, item["subtitle"], .48, .98, 12.2, 15, color=slate)
        if "rows" in item:
            if not 1 <= len(item["rows"]) <= 4:
                raise ValueError("Use one to four text rows.")
            for i, (topic, finding, detail) in enumerate(item["rows"]):
                top = 1.82 + i * 1.34
                label(slide, topic, .48, top, 2.68, 16, True, blue)
                label(slide, finding, 3.3, top, 9.42, 16, True)
                label(slide, detail, 3.3, top + .44, 9.42, 14, color=slate)
            continue

        if "table" in item:
            add_table(slide, item["table"], item.get("widths"))
            audit[-1]["table_rows"] = len(item["table"]) - 1
        else:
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
            audit[-1].update(figure=item["figure"], sha256=sha256(png).hexdigest())
        label(slide, item["finding"], .48, 6.48, 12.2, 13.5, True)
        label(slide, item["detail"], .48, 6.88, 12.2, 13, color=slate)

    if "required_figures" in spec:
        actual = [p["figure"] for p in audit if "figure" in p]
        if actual != spec["required_figures"]:
            raise ValueError("Plot order or coverage differs from the source inventory.")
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
    saved = Presentation(BytesIO(output.getvalue()))
    for slide, item, record in zip(saved.slides, [spec, *spec["pages"]], audit, strict=True):
        if "sha256" in record:
            pictures = [sha256(s.image.blob).hexdigest() for s in slide.shapes if hasattr(s, "image")]
            if pictures != [record["sha256"]]:
                raise ValueError(f"Figure mismatch on slide {record['slide']}.")
        if "notes" in item and slide.notes_slide.notes_text_frame.text != item["notes"]:
            raise ValueError("Speaker notes changed during export.")
        if "table" in item:
            table = next(s.table for s in slide.shapes if s.has_table)
            if [[cell.text for cell in row.cells] for row in table.rows] != item["table"]:
                raise ValueError("Table values changed during export.")
    return output.getvalue(), audit


def main(manifest):
    inputs = manifest["inputs"]
    spec = json.loads(Path(inputs["outline"]["path"]).read_text(encoding="utf-8-sig"))
    contents, audit = build(spec, inputs)
    Path("report.pptx").write_bytes(contents)
    Path("slide_index.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
