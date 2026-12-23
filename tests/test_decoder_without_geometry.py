from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from stdio_service import _run_detector
from structural.detector import NO_NOTEHEADS


class DecoderWithoutGeometry(TestCase):
    def test_only_finished_decoder_evidence_can_survive_missing_noteheads(self):
        with TemporaryDirectory() as temp:
            tile = Path(temp) / 'tiles.npy'
            tile.write_bytes(b'captured')
            for tap in (tile, SimpleNamespace(height=2400)):
                detector = Mock(side_effect=ValueError(NO_NOTEHEADS))
                self.assertEqual(_run_detector(detector, 'input', {}, tap),
                                 {'decoder_only': 'no_noteheads'})
                detector.assert_called_once_with('input')
            for tap in (None, tile.with_name('missing'), SimpleNamespace()):
                with self.assertRaisesRegex(ValueError, NO_NOTEHEADS):
                    _run_detector(Mock(side_effect=ValueError(NO_NOTEHEADS)), 'input', {}, tap)

    def test_unrelated_errors_and_normal_results_are_unchanged(self):
        tap = SimpleNamespace(height=24)
        with self.assertRaisesRegex(ValueError, 'grid'):
            _run_detector(Mock(side_effect=ValueError('invalid grid')), 'input', {}, tap)
        result = {'systems': [1, 2]}
        self.assertIs(_run_detector(Mock(return_value=result), 'input', {}, tap), result)
