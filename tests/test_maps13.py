"""Support both pre-0.13 stack products and stacks with a foreground map."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
import pytest
from astropy.io import fits
from PySide6.QtWidgets import QApplication, QButtonGroup

from starweave.stack_maps import MapDialog, Maps


def _stack(mask):
    primary = fits.PrimaryHDU(np.zeros((3, 12, 31), np.float32))
    primary.header['NCOMBINE'] = 4
    count = np.full((12, 31), 4, np.int32)
    count[8:] = count[2:5, 3] = count[:, 0] = 1
    hdus = fits.HDUList([
        primary, fits.ImageHDU(count, name='COVERAGE'),
        fits.ImageHDU(np.zeros_like(count), name='REJECTED'),
        fits.ImageHDU(np.full(31, 8, np.float32), name='SKYLINE'),
    ])
    if mask is not None:
        hdus.append(fits.ImageHDU(mask, name='FOREGROUND'))
    return hdus


@pytest.mark.parametrize('mask', [
    None, np.ones((13, 31), np.uint8), np.ones((12, 31), np.float32), np.full((12, 31), 2, np.uint8)
])
def test_no_valid_foreground_map_still_shows_other_maps(mask):
    app = QApplication.instance() or QApplication([])
    maps = Maps.read(_stack(mask))
    assert maps.foreground is None and maps.render(0)[3, 3] > 0
    dlg = MapDialog(None, maps)
    controls = dlg.findChild(QButtonGroup)
    assert controls.button(0).isEnabled() and controls.button(1).isEnabled()
    assert not controls.button(3).isEnabled() and '없습니다' in controls.button(3).toolTip()
    dlg.close()
    app.processEvents()


def test_map_matches_saved_mask_and_excludes_ground_and_low_coverage(tmp_path):
    app = QApplication.instance() or QApplication([])
    mask = np.zeros((12, 31), np.uint8)
    mask[2:5, 3] = 1
    path = tmp_path / 'stack.fits'
    _stack(mask).writeto(path)
    with fits.open(path, memmap=True, do_not_scale_image_data=True) as layers:
        maps = Maps.read(layers)
        np.testing.assert_array_equal(maps.render(3) > 0, mask)
        dlg = MapDialog(None, maps)
        dlg.show()
        app.processEvents()
        dlg.findChild(QButtonGroup).button(3).click()
        assert '민트색' in dlg.caption.text()
        image = dlg.viewer.item.pixmap().toImage()
        assert image.pixelColor(3, 2).green() > 200
        assert image.pixelColor(0, 2).green() == image.pixelColor(3, 9).green() == 0
        dlg.inspect(3, 3)
        assert '나무·건물 고정' in dlg.legend.text()
        dlg.inspect(3, 9)
        assert '나무·건물 고정' not in dlg.legend.text()
        dlg.close()
        app.processEvents()
