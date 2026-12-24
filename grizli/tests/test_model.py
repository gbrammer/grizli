"""
Tests of `grizli.model`
"""

import numpy as np

from grizli import model


class FlatTraceConf:
    """
    Minimal grism configuration with a horizontal trace at a fixed offset
    """

    def __init__(self, dy):
        self.dy = dy
        self.conf_file = "flat_trace"
        self.conf_dict = {}
        self.dxlam = {"A": np.arange(10, 110)}
        wave = np.linspace(1.0e4, 3.0e4, 512)
        self.sens = {"A": {"WAVELENGTH": wave, "SENSITIVITY": np.ones(512)}}

    def get_beam_trace(self, x=0, y=0, dx=0.0, beam="A", fwcpos=None):
        dx = np.asarray(dx, dtype=float)
        return np.full(dx.shape, float(self.dy)), 1.5e4 + 50.0 * dx


def trace_residual(dy, yoffset=0.0, npix=128):
    """
    Flux-weighted row of a dispersed point source, relative to the row of the
    source plus the trace offset
    """
    direct = np.zeros((npix, npix), dtype=np.float32)
    y0 = x0 = npix // 2 - 1
    direct[y0, x0] = 1.0

    disp = model.GrismDisperser(
        id=1,
        direct=direct,
        segmentation=np.ones_like(direct),
        conf=FlatTraceConf(dy),
        beam="A",
        yoffset=yoffset,
    )
    disp.compute_model()

    profile = disp.model.sum(axis=1)
    assert profile.sum() > 0

    yc = (profile * np.arange(npix)).sum() / profile.sum()
    return yc - (y0 + dy + yoffset)


def test_trace_offset_row():
    """
    The model has to follow the trace for any offset, also for offsets below
    -20 pixels, e.g., NIRCam module A GRISMR
    """
    reference = trace_residual(9.4)

    for dy in [43.6, 9.4, 0.3, 0.0, -0.3, -19.5, -20.0, -20.3, -24.65, -45.8]:
        assert np.allclose(trace_residual(dy), reference, atol=1.0e-3)


def test_add_ytrace_offset_row():
    """
    Same as above but where `add_ytrace_offset` moves the trace
    """
    reference = trace_residual(9.4)

    for yoffset in [-10.0, -20.3, -30.1, -34.05]:
        assert np.allclose(
            trace_residual(9.4, yoffset=yoffset), reference, atol=1.0e-3
        )
