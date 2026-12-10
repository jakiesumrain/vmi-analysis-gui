"""Check the actual file interfaces of all GUI-backed analysis modules."""

from pathlib import Path
import sys
import tempfile
import unittest

from vmi_analysis.centroiding.options import centroid_cli_args, load_settings
from vmi_analysis.gui.jobs import Job, Stage
from vmi_analysis.gui.resources import Access, canonical_path, command_access, job_access
from vmi_analysis.paths import CENTROID_DIR, CIRCULARIZATION_DIR


def access(module, args=(), cwd=None):
    return command_access([sys.executable, '-m', 'vmi_analysis.' + module, *args], cwd)


class JobResourcesTests(unittest.TestCase):
    def test_jobs_with_independent_files_can_share_the_centroid_output_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            centroid_module = 'centroiding.process_andor_vmi_PICASSO_v5_h5_batch'
            args = ['--output-dir', 'experiment/analysis']
            centroid = access(centroid_module, args, folder)

            def map_access(path):
                return access('gmd.build_gmd_map', ['--output-path', path], folder)

            map_path = 'experiment/analysis/gmd_map_all.txt'
            mapping = map_access(map_path)
            dump = access('ion_luna', ['--input', 'ions', '--output', 'experiment/analysis/ions.h5',
                                       '--metadata-output', 'experiment/analysis/ions_metadata.h5',
                                       '--split-acquisitions'], folder)
            pairing = access('shot_pairing', ['--report-output', 'experiment/analysis/shot-pairing.json'], folder)
            accumulate = access('imaging.h5_accumulate_fast_gmd', ['--output-path', 'experiment/analysis/sum.txt'], folder)
            for other in (mapping, dump, pairing, accumulate):
                self.assertIsNone(centroid.conflict(other))
                self.assertIsNone(other.conflict(centroid))
            for path in ('experiment', 'experiment/analysis', 'experiment/analysis/energy_spectrum.csv',
                         'experiment/analysis/vmi_2d_raw.npy', 'experiment/analysis/04_final_summary.png',
                         'experiment/analysis/vmi_results_raw.h5'):
                with self.subTest(path=path):
                    self.assertIsNotNone(centroid.conflict(map_access(path)))
                    self.assertIsNotNone(map_access(path).conflict(centroid))
            weighted = access(centroid_module, [*args, '--gmd-weighting', '--gmd-map-path', map_path], folder)
            self.assertIsNotNone(mapping.conflict(weighted))

            spectrum = Path(folder) / 'experiment/analysis/energy_spectrum.csv'
            spectrum.parent.mkdir(parents=True)
            spectrum.touch()
            (Path(folder) / map_path).hardlink_to(spectrum)
            self.assertIsNotNone(mapping.conflict(centroid))
            self.assertIsNotNone(centroid.conflict(mapping))

    def test_centroid_modes_reserve_the_outputs_the_command_can_produce(self):
        module = 'centroiding.process_andor_vmi_PICASSO_v5_h5_batch'
        base = ['--output-dir', 'out', '--gmd-weighting', '--gmd-map-path', 'map.txt']
        tuning = access(module, [*base, '--tuning-only'])
        self.assertEqual(tuning.writes, {canonical_path(f'out/01_tuning_check_picasso.{ext}')
                                         for ext in ('npz', 'png')})
        self.assertNotIn(canonical_path('map.txt'), tuning.reads)
        checkpoint = access(module, [*base, '--checkpoint-only', '--checkpoint-cache', 'cache'])
        self.assertEqual(checkpoint.writes, {canonical_path('out/checkpoint.json'), canonical_path('cache')})
        self.assertNotIn(canonical_path('map.txt'), checkpoint.reads)
        destination = canonical_path('another/location/events.h5')
        batch = access(module, [*base, '--no-abel', '--checkpoint-file', str(destination)])
        self.assertEqual(batch.writes, {destination, *(canonical_path(f'out/{name}') for name in (
            'vmi_2d_raw.npy', '04_final_summary.npz', '04_final_summary.png'))})

    def test_gmd_map_producer_conflicts_with_accumulate_reader_only_when_enabled(self):
        with tempfile.TemporaryDirectory() as folder:
            producer = access('gmd.build_gmd_map', ['--h5-dir', 'raw', '--gmd-path', 'timestamps.txt',
                                                   '--output-path', 'map.txt'], folder)
            args = ['--h5-dir', 'raw', '--output-path', 'sum.txt', '--gmd-map-path', 'map.txt']
            reader = access('imaging.h5_accumulate_fast_gmd', args, folder)
            self.assertIsNone(producer.conflict(reader))
            reader = access('imaging.h5_accumulate_fast_gmd', [*args, '--enable-gmd'], folder)
            self.assertIsNotNone(producer.conflict(reader))
            self.assertIn(canonical_path('sum.png', folder), reader.writes)

    def test_dark_frame_producer_is_reserved_by_both_background_consumers(self):
        producer = access('centroiding.compute_dark', ['--dark-dir', 'raw-dark', '--method', 'mean',
                                                      '--output-dir', str(CENTROID_DIR)])
        settings = load_settings()
        vmi = settings['vmi_picasso']
        vmi.update(h5_dir='raw', dark_file='dark_mean.npy', gmd_map_path='map.txt')
        vmi['processing'].update(enable_dark_subtraction=True, enable_flat_field=True,
                                 flat_field_file='flat.npy')
        vmi['gmd']['enable_gmd_weighting'] = True
        centroid = access('centroiding.process_andor_vmi_PICASSO_v5_h5_batch', centroid_cli_args(settings), CENTROID_DIR)
        self.assertIsNotNone(producer.conflict(centroid))
        self.assertIn(canonical_path('flat.npy', CENTROID_DIR), centroid.reads)
        self.assertIn(canonical_path('map.txt', CENTROID_DIR), centroid.reads)
        self.assertIn(canonical_path('vmi_output/vmi_results_raw.h5', CENTROID_DIR), centroid.writes)
        movie = access('imaging.h5_play_frames_movie', ['--h5-dir', 'raw', '--dark-path',
                       str(CENTROID_DIR / 'dark_mean.npy'), '--dump-frames', 'preview', '--no-save-movie'])
        self.assertIsNotNone(producer.conflict(movie))
        self.assertEqual(movie.writes, frozenset([canonical_path('preview')]))

    def test_movie_output_includes_the_gif_fallback(self):
        movie = access('imaging.h5_play_frames_movie', ['--h5-dir', 'data', '--movie-dir', 'movies',
                                                      '--movie-ext', '.mp4'])
        self.assertEqual(movie.writes, frozenset([canonical_path('movies/data.mp4'), canonical_path('movies/data.gif')]))

    def test_binning_can_share_the_output_directory_but_waits_for_the_active_checkpoint(self):
        centroid = access('centroiding.process_andor_vmi_PICASSO_v5_h5_batch', ['--output-dir', 'out'])
        module = 'centroiding.vmi_histogram_gmd_bins'
        args = ['--gmd-map-path', 'map.txt', '--output-dir', 'out', '--weight-mode', 'none', '--thresholds', '1e-8']
        independent = access(module, [*args, '--checkpoint-path', 'out/events.h5'])
        self.assertIsNone(centroid.conflict(independent))
        self.assertEqual(independent.writes, {canonical_path(f'out/{name}') for name in (
            'vmi_2d_gmd_all.npy', 'vmi_gmd_bins.png',
            'vmi_2d_gmd_bin0_minusinf_1.00e-08.npy', 'vmi_2d_gmd_bin1_1.00e-08_plusinf.npy')})
        dependent = access(module, [*args, '--checkpoint-path', 'out/vmi_results_raw.h5'])
        self.assertIsNotNone(centroid.conflict(dependent))

    def test_circularization_and_gmd_bin_inversion_reserve_inputs_and_outputs(self):
        single = access('circularization.circularization', ['--input', 'image.txt', '--output', 'circ.txt',
                         '--extracted', 'fit.txt', '--reassign-file', 'radial.txt', '--plot-dir', 'plots'])
        self.assertIn(canonical_path('fit.txt'), single.reads)
        self.assertIn(canonical_path('radial.txt'), single.reads)
        self.assertIn(canonical_path('plots'), single.writes)
        quiet = access('circularization.circularization', ['--no-plots'])
        self.assertNotIn(canonical_path('trig_fit_plots'), quiet.writes)
        pyabel = access('circularization.process_gmd_bins', ['--bin-dir', 'bins', '--output-dir', 'pes'])
        self.assertIn(canonical_path('bins'), pyabel.reads)
        self.assertEqual(pyabel.writes, {canonical_path('pes')})
        self.assertIn(canonical_path(CIRCULARIZATION_DIR / 'extracted-FOC100eV-20260710.txt'), pyabel.reads)
        default_output = access('circularization.process_gmd_bins', ['--weight-suffix=', '--pyabel-method', 'hansenlaw'])
        self.assertEqual(default_output.writes,
                         {canonical_path(CIRCULARIZATION_DIR / 'gmd_bins_results_pyabel_hansenlaw')})

    def test_pipeline_reserves_outputs_of_all_stages_before_it_starts(self):
        pipeline = Job(name='Pipeline', stages=[
            Stage('map', [sys.executable, '-m', 'vmi_analysis.gmd.build_gmd_map', '--output-path', 'map.txt']),
            Stage('bins', [sys.executable, '-m', 'vmi_analysis.centroiding.vmi_histogram_gmd_bins',
                           '--checkpoint-path', 'events.h5', '--output-dir', 'bins'])])
        resources = job_access(pipeline)
        self.assertIn(canonical_path('map.txt'), resources.writes)
        histogram = canonical_path('bins/vmi_2d_gmd_all_w-gmd_norm.npy')
        self.assertIn(histogram, resources.writes)
        self.assertIn(canonical_path('events.h5'), resources.reads)
        self.assertIsNotNone(resources.conflict(Access(reads=frozenset([histogram]))))


if __name__ == '__main__':
    unittest.main()
