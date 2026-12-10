"""Suppress visible console window popups (e.g., ptxas.exe / cl.exe) from torch.compile on Windows.

Loaded automatically by every Python process (including torch._inductor compile workers)
when this directory is prepended to PYTHONPATH.
"""
import sys

if sys.platform == "win32":
    import subprocess as _sp

    _CREATE_NO_WINDOW = 0x08000000
    _CREATE_NEW_CONSOLE = 0x00000010
    _DETACHED_PROCESS = 0x00000008

    if not getattr(_sp.Popen.__init__, "_byteweave_no_window_patched", False):
        _orig_popen_init = _sp.Popen.__init__

        def _no_window_popen_init(self, *args, **kwargs):
            cf = kwargs.get("creationflags", 0) or 0
            if not (cf & (_CREATE_NEW_CONSOLE | _DETACHED_PROCESS)):
                kwargs["creationflags"] = cf | _CREATE_NO_WINDOW
            return _orig_popen_init(self, *args, **kwargs)

        _no_window_popen_init._byteweave_no_window_patched = True
        _sp.Popen.__init__ = _no_window_popen_init
