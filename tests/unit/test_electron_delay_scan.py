import asyncio
from io import BytesIO
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

from vmi_analysis.centroiding.options import load_settings, parse_centroid_args
from vmi_analysis.centroiding.plot_data import RAW_IMAGE, SPECTRUM_CSV, SUMMARY_DATA, save_plot_data
from vmi_analysis.gui.panels.electron_delay_scan import (
    PBASEX_SPECTRUM, YIELD_SCENARIOS, electron_scan_job, electron_window_yields, electron_yield_figure, find_saved_scan,
    fit_asls_baseline, histogram_figure, match_ion_gmd2, read_spectrum, save_scan_settings, show_electron_yields,
    show_results, spectrum_figure,
)
from vmi_analysis.gui.jobs import Job


class ElectronDelayScanTests(unittest.TestCase):
    def test_backend_switch_preserves_pyabel_form_values(self):
        from nicegui import Client, ui
        from vmi_analysis.gui.panels import electron_delay_scan as panel

        client = Client(ui.page("/_test_electron_delay_inversion_backend"))
        self.addCleanup(client.delete)
        jobs = Mock()
        jobs.jobs.return_value = []
        store = {"electron_delay_scan.abel_method": "daun", "electron_delay_scan.daun_nonnegative": True,
                 "electron_delay_scan.abel_center_x": 476, "electron_delay_scan.abel_rotation_deg": 90}
        with client, patch("vmi_analysis.gui.shared.settings_store", return_value=store):
            panel.build(jobs)
            fields = {getattr(element, "label", None) or getattr(element, "text", None): element
                      for element in client.elements.values()}
            backend = fields["Inversion backend"]
            method = fields["Abel method"]
            basis_grid = fields["pBASEX basis (.h5)"].parent_slot.parent
            self.assertEqual(backend.value, "pyabel")
            self.assertFalse(basis_grid.visible)
            backend.value = "pbasex"
            self.assertTrue(basis_grid.visible)
            self.assertFalse(method.parent_slot.parent.visible)
            self.assertFalse(fields["Symmetry axis"].parent_slot.parent.visible)
            backend.value = "pyabel"
            self.assertEqual(method.value, "daun")
            self.assertTrue(fields["Nonnegative reconstruction"].value)
            self.assertEqual(fields["Abel center X (histogram px)"].value, 476)
            self.assertEqual(fields["Abel rotation (° CCW)"].value, 90)

    def test_julia_backend_keeps_the_centroid_cache_and_fits_each_delay_histogram(self):
        from vmi_analysis.gui.panels import electron_delay_scan as panel

        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "scan"
            delay = source / "185p5_ele"
            delay.mkdir(parents=True)
            (delay / "RAW-fixture.h5").touch()
            basis = root / "basis.h5"
            basis.touch()
            repo = root / "PBASEX-Julia"
            settings = load_settings()
            settings["vmi_picasso"]["histogram"]["resolution_factor"] = 2
            settings["vmi_picasso"]["histogram"]["abel_rotation_deg"] = -90
            with patch.object(panel, "centroid_settings", return_value=settings), \
                    patch.object(panel, "julia_executable"), patch.object(panel, "pbasex_repo_path", return_value=repo):
                job = electron_scan_job(source, root / "output", 5, 300, .001, backend="pbasex",
                                        basis=basis, repo=repo, center=(18, 24), quadrants=("ul",),
                                        regularization=100)
            centroid, pbasex = job.stages
            args = parse_centroid_args(centroid.cmd[3:])
            self.assertFalse(args.settings["vmi_picasso"]["histogram"]["enable_abel"])
            self.assertEqual(args.checkpoint_cache, root / "output" / "electron-delay-checkpoints" / source.name / delay.name)
            spectrum = Path(job.extra["results"][0][2])
            self.assertEqual(Path(pbasex.cmd[4]), spectrum.with_name(RAW_IMAGE))
            self.assertEqual(spectrum.name, PBASEX_SPECTRUM)
            options = dict(zip(pbasex.cmd[9::2], pbasex.cmd[10::2], strict=True))
            for key, expected in {"alpha": ".001", "regularization": "100", "rotation": "270",
                                  "center-x": "19", "center-y": "25", "resolution": "1"}.items():
                self.assertEqual(float(options["--" + key]), float(expected))
            self.assertEqual(options["--quadrants"], "ul")

    def test_native_pbasex_csv_supplies_the_isotropic_spectrum(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / PBASEX_SPECTRUM
            path.write_text("kind,order,coordinate,value\nnative,0,0,1\nnative,2,0,0.2\n"
                            "native,0,2,4\nnative,2,2,0.3\n", encoding="utf-8")
            self.assertEqual(read_spectrum(path), ([0., 2.], [1., 4.]))

    def test_histogram_preview_groups_bins_and_preserves_detector_extent(self):
        counts = np.ones((3, 201))
        figure = histogram_figure(counts)
        heatmap, = figure.data
        preview = np.asarray(heatmap.customdata)
        self.assertEqual(preview.shape, (2, 101))
        self.assertEqual(preview[0, 0], 4)
        self.assertEqual(preview[-1, -1], 1)
        self.assertEqual(preview.sum(), counts.sum())
        self.assertEqual(tuple(heatmap.x[-2:]), (199.5, 200.5))
        self.assertEqual(tuple(figure.layout.yaxis.range), (-.5, 2.5))
        self.assertEqual(figure.layout.yaxis.scaleanchor, "x")

    def test_saved_histogram_appears_beside_its_spectrum_in_the_panel_and_deck(self):
        from nicegui import Client, ui
        from PIL import Image
        from pptx import Presentation
        from vmi_analysis.gui.plot_deck import plot_deck

        with TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = root / "185p5_ele", root / "186p0_ele"
            for delay in (first, second):
                delay.mkdir()
                (delay / SPECTRUM_CSV).write_text("energy,intensity\n0,1\n2,4\n", encoding="utf-8")
            np.save(first / RAW_IMAGE, np.ones((3, 3)))
            third = root / "186p5_ele"
            third.mkdir()
            np.save(third / RAW_IMAGE, np.ones((3, 3)))
            job = Job("Electron Delay Scan", extra=dict(
                source=str(root), alpha=None, axis_options={"x": {}, "y": {}},
                results=[(185.5, first.name, str(first / SPECTRUM_CSV), True),
                         (186.0, second.name, str(second / SPECTRUM_CSV), True),
                         (186.5, third.name, str(third / SPECTRUM_CSV), True)]))
            client = Client(ui.page("/_test_electron_delay_histograms"))
            self.addCleanup(client.delete)
            with client, patch("vmi_analysis.gui.panels.electron_delay_scan.file_url", return_value="/test.csv"), \
                    patch("vmi_analysis.gui.panels.electron_delay_scan.powerpoint_button") as export:
                show_results(job)
            charts = [element for element in client.elements.values() if isinstance(element, ui.plotly)]
            histogram, spectrum, legacy_spectrum, standalone_histogram = charts
            self.assertEqual(histogram.figure["data"][0]["type"], "heatmap")
            self.assertEqual(spectrum.figure["data"][0]["type"], "scatter")
            self.assertIs(histogram.parent_slot, spectrum.parent_slot)
            self.assertIsNot(histogram.parent_slot, legacy_spectrum.parent_slot)

            slides = export.call_args.args[1]
            self.assertEqual(len(slides), 3)
            self.assertIs(slides[1][2], legacy_spectrum)
            self.assertIs(slides[2][2], standalone_histogram)
            images = []
            for width, color in ((510, "navy"), (780, "white")):
                buffer = BytesIO()
                Image.new("RGB", (width, 590), color).save(buffer, "PNG")
                images.append(buffer.getvalue())
            with patch("vmi_analysis.gui.panels.electron_delay_scan.capture_plot",
                       new_callable=AsyncMock, side_effect=images) as capture:
                pair = asyncio.run(slides[0][2]())
            self.assertEqual([call.args[0] for call in capture.call_args_list], [histogram, spectrum])

            deck = Presentation(BytesIO(plot_deck([(*slides[0][:2], pair), (*slides[1][:2], images[1])])))
            left, right = list(deck.slides[0].shapes)[2:]
            self.assertEqual((left.image.blob, right.image.blob), tuple(images))
            self.assertLess(left.left + left.width, right.left)
            self.assertEqual(left.top, right.top)
            self.assertLess(right.left + right.width, deck.slide_width)
            self.assertEqual(len(deck.slides[1].shapes), 3)

    def test_scan_uses_its_own_abel_center_and_quadrants(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "scan"
            delay = source / "185p5_ele"
            delay.mkdir(parents=True)
            (delay / "RAW-fixture.h5").touch()
            settings = load_settings()
            settings["vmi_picasso"]["histogram"].update(
                quadrant_ul=False, abel_brightest=False, abel_center_x=476, abel_center_y=473)
            with patch("vmi_analysis.gui.panels.electron_delay_scan.centroid_settings", return_value=settings):
                job = electron_scan_job(source, root / "output", 5, 300, None,
                                        quadrants=("ul",), symmetry_axis="both")
                fixed = electron_scan_job(source, root / "output", 5, 300, None, center=(470, 480))
            args = parse_centroid_args(job.stages[0].cmd[3:])
            self.assertIsNone(args.abel_center)
            self.assertEqual(parse_centroid_args(fixed.stages[0].cmd[3:]).abel_center, [470, 480])
            self.assertEqual(args.quadrant_options, {"use_quadrants": (False, True, False, False),
                                                    "symmetry_axis": (0, 1)})

    def test_reload_selects_matching_source_or_opens_an_exact_legacy_run(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            source = root / "ODLele4"
            source_input = root / "ODL4"
            for run_id, input_path in (("11111111", source), ("22222222", root / "different-scan")):
                run = root / f"electron-delay-scan-{run_id}"
                delay = run / "182p2_ele"
                delay.mkdir(parents=True)
                np.save(delay / RAW_IMAGE, np.ones((3, 3)))
                job = Job("Electron Delay Scan", extra=dict(
                    output=str(run), source=str(input_path),
                    requested_source=str(source_input if input_path == source else input_path),
                    alpha=.001, backend="pbasex", quadrants=["ul", "ll"], results=[
                        (182.2, delay.name, str(delay / PBASEX_SPECTRUM), True),
                        (183.4, "183p4_ele", str(run / "183p4_ele" / PBASEX_SPECTRUM), False),
                    ]))
                save_scan_settings(job)
            loaded = find_saved_scan(root, source_input)
            self.assertEqual(loaded["source"], str(source))
            self.assertEqual(loaded["quadrants"], ["ul", "ll"])
            self.assertEqual(loaded["alpha"], .001)
            self.assertEqual([row[-1] for row in loaded["results"]], [True, False])

            legacy = root / "electron-delay-scan-33333333"
            delay = legacy / "185p25_ele"
            delay.mkdir(parents=True)
            (delay / SPECTRUM_CSV).touch()
            save_plot_data(delay / SUMMARY_DATA, {"alpha": None, "x_min": 0, "x_max": 20})
            reopened = find_saved_scan(legacy, source)
            self.assertIsNone(reopened["alpha"])
            self.assertEqual(reopened["axis_options"]["x"]["range"], [0, 20])
            self.assertEqual(reopened["results"], [(185.25, delay.name, str(delay / SPECTRUM_CSV), True)])

    def test_integrates_nonuniform_samples_and_subtracts_endpoint_line(self):
        energy = [0.1, 5, 16, 21, 22, 24, 28, 31]
        intensity = [2, 2, 2, 2, 2, 8, 5, 5]
        low, high, ratio = electron_window_yields(energy, intensity)["endpoint"]
        self.assertAlmostEqual(low, 29.8)
        self.assertAlmostEqual(high, 15)
        self.assertAlmostEqual(ratio, 15 / 29.8)

    def test_yield_charts_keep_independent_y_limits_when_normalized(self):
        from nicegui import Client, ui

        client = Client(ui.page("/_test_electron_yield_ranges"))
        self.addCleanup(client.delete)
        points = [(182.2, "182p2_ele", 10, 5, .5)]
        scenarios = dict.fromkeys(YIELD_SCENARIOS, points)
        with client:
            slides = show_electron_yields(scenarios, True)
            fields = [element for element in client.elements.values() if isinstance(element, ui.number)]
            for label, value in (("0–15 eV Y min", 2), ("0–15 eV Y max", 8), ("22–28 eV Y min", -1),
                                 ("22–28 eV Y max", 3), ("Y min", .2), ("Y max", .7)):
                next(field for field in fields if field.label == label).value = value
            checkbox = next(element for element in client.elements.values() if isinstance(element, ui.checkbox)
                            and element.text == "Normalize by mean GMD2")
            checkbox.enable()
            checkbox.value = True

        yields, ratio = slides[0][2].figure["layout"], slides[1][2].figure["layout"]
        self.assertEqual(list(yields["yaxis"]["range"]), [2, 8])
        self.assertEqual(list(yields["yaxis2"]["range"]), [-1, 3])
        self.assertEqual(list(ratio["yaxis"]["range"]), [.2, .7])
        self.assertIn("arb. units/nA", yields["yaxis2"]["title"]["text"])
        self.assertNotIn("range", slides[2][2].figure["layout"]["yaxis"])

    def test_missing_window_endpoint_leaves_a_gap_and_negative_peak_is_retained(self):
        self.assertEqual(electron_window_yields([1, 15, 22, 27], [2, 2, 2, 2])["endpoint"], (28., None, None))
        self.assertEqual(electron_window_yields([0, 15, 22, 25, 28], [0, 0, 2, 1, 2])["endpoint"], (0., -3., None))

    def test_four_scenarios_share_the_asls_residual_and_have_distinct_denominators(self):
        energy = [0, 15, 22, 25, 28]
        intensity = [3, 3, 2, 6, 2]
        scenario = electron_window_yields(energy, intensity, asls=[1, 1, 1, 1, 1])
        self.assertEqual(scenario["raw"], (45., 24., 24/45))
        self.assertEqual(scenario["endpoint"], (45., 12., 12/45))
        self.assertEqual(scenario["asls_upper"], (45., 18., 18/45))
        self.assertEqual(scenario["asls_both"], (30., 18., 18/30))

    def test_calibrated_spectrum_initially_hides_baselines_and_energy_windows(self):
        energy, intensity = [0, 15, 22, 25, 28], [3, 3, 2, 6, 2]
        baseline = fit_asls_baseline(intensity)
        fig = spectrum_figure((energy, intensity), True, {"x": {}, "y": {}}, asls=baseline)
        self.assertEqual(tuple(trace.name for trace in fig.data[1:]), ("AsLS baseline", "Endpoint baseline"))
        self.assertEqual(tuple(trace.visible for trace in fig.data[1:]), (False, False))
        self.assertEqual([(shape.x0, shape.x1, shape.visible) for shape in fig.layout.shapes],
                         [(0, 15, False), (22, 28, False)])

    def test_delay_figures_use_matching_axes_and_preserve_failed_delays(self):
        points = [(184, "second", None, None, None), (183, "first", 12, 3, 0.25)]
        yields = electron_yield_figure(points)
        ratio = electron_yield_figure(points, ratio=True)
        self.assertEqual(tuple(yields.data[0].y), (12, None))
        self.assertEqual(tuple(yields.data[1].y), (3, None))
        self.assertEqual(yields.layout.yaxis2.side, "right")
        self.assertEqual(tuple(ratio.data[0].y), (0.25, None))
        self.assertFalse(ratio.data[0].connectgaps)
        self.assertEqual(ratio.layout.xaxis2, yields.layout.xaxis2)
        self.assertEqual(ratio.layout.xaxis2.title.text, "Delay time (ps)")
        self.assertEqual(ratio.layout.xaxis.title.text, "Delay position (mm)")

    def test_ion_gmd2_matches_by_position_and_normalizes_both_curves(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "ion-delay-energy.csv"
            path.write_text(
                "delay_mm,mean_gmd2_na\n"
                "183.399994,12\n184.6,0\n185.835,4\n185.835010,5\n186.1053,10\n",
                encoding="utf-8")
            matches = match_ion_gmd2(path, [183.4, 184.6, 185.835, 186.105])
            self.assertEqual(matches, {183.4: 12})
            path.write_text("delay_mm,mean_energy_ev\n183.4,4\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "mean_gmd2_na"):
                match_ion_gmd2(path, [183.4])
        points = [(183.4, "first", 120, 30, 0.25), (184.6, "second", 60, 60, 1)]
        yields = electron_yield_figure(points, gmd2_by_delay=matches)
        ratio = electron_yield_figure(points, ratio=True, gmd2_by_delay=matches)
        self.assertEqual(tuple(yields.data[0].y), (10, None))
        self.assertEqual(tuple(yields.data[1].y), (2.5, None))
        self.assertIn("arb. units/nA", yields.layout.yaxis2.title.text)
        self.assertEqual(tuple(ratio.data[0].y), (0.25, 1))
