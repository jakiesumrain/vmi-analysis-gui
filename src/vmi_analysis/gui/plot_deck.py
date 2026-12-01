"""Export workbench plots to a PowerPoint deck."""

from base64 import b64decode
from importlib.resources import files
from io import BytesIO
from pathlib import Path

from nicegui import run, ui

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt


PLOT_CAPTURE = files("vmi_analysis.gui.assets").joinpath("plot_export.js").read_text(encoding="utf-8")
POWERPOINT_MIME = "application/vnd.openxmlformats-officedocument.presentationml.presentation"


def plot_deck(slides):
    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(40 / 3), Inches(7.5)
    margin, plot_top = Inches(0.55), Inches(1.45)
    width = deck.slide_width - 2 * margin
    height = deck.slide_height - plot_top - margin

    for title, subtitle, png in slides:
        slide = deck.slides.add_slide(deck.slide_layouts[6])
        for text, top, size, color in (
            (title, 0.29, 27, RGBColor(25, 44, 83)),
            (subtitle, 0.88, 15, RGBColor(71, 85, 105)),
        ):
            box = slide.shapes.add_textbox(margin, Inches(top), width, Inches(0.54))
            paragraph = box.text_frame.paragraphs[0]
            paragraph.text = text
            paragraph.font.name = "Arial"
            paragraph.font.size = Pt(size)
            paragraph.font.bold = top < 0.5
            paragraph.font.color.rgb = color

        if png:
            picture = slide.shapes.add_picture(BytesIO(png), margin, plot_top)
            ratio = min(width / picture.width, height / picture.height)
            picture.width = round(picture.width * ratio)
            picture.height = round(picture.height * ratio)
            picture.left = (deck.slide_width - picture.width) // 2
            picture.top = plot_top + (height - picture.height) // 2

    buffer = BytesIO()
    deck.save(buffer)
    return buffer.getvalue()


async def capture_plot(chart):
    result = await ui.run_javascript(f"return await ({PLOT_CAPTURE})({chart.id})", timeout=30)
    if not isinstance(result, dict) or not result.get("image", "").startswith("data:image/png;base64,"):
        raise ValueError(result.get("error", "Could not capture a plot.") if isinstance(result, dict)
                         else "Could not capture a plot.")
    return b64decode(result["image"].split(",", 1)[1], validate=True)


def powerpoint_button(prefix, slides, *, dataset_name=None):
    """Download the current charts using the common slide layout."""
    filename = f"{prefix}-{dataset_name}.pptx" if dataset_name else f"{prefix}.pptx"

    async def export():
        button.disable()
        progress.set_visibility(True)
        try:
            images = []
            for index, (title, subtitle, source) in enumerate(slides, 1):
                progress.set_text(f"Preparing slide {index} of {len(slides)}…")
                if isinstance(source, Path):
                    png = await run.io_bound(source.read_bytes)
                elif source is not None:
                    png = await capture_plot(source)
                else:
                    png = None
                images.append((title, subtitle, png))
            content = await run.io_bound(plot_deck, images)
            ui.download.content(content, filename, POWERPOINT_MIME)
        except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
            ui.notify(str(exc), type="warning")
        finally:
            if not button.is_deleted:
                button.enable()
                progress.set_visibility(False)

    button = ui.button("Export to PowerPoint", icon="slideshow", on_click=export).props("flat")
    progress = ui.label().classes("vmi-caption").props("role=status")
    progress.set_visibility(False)
