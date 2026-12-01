"""PyInstaller desktop entrypoint for Wish Upon A Star."""
import glob
import multiprocessing
import os
import sys

if sys.platform.startswith("linux"):
    flags = os.environ.get("QTWEBENGINE_CHROMIUM_FLAGS", "")
    # No DRM render node (e.g. WSL2 / VMs without vGPU): avoid DMA-BUF hardware
    # compositing and serve WebGL2 cleanly through SwiftShader.
    if not glob.glob("/dev/dri/renderD*"):
        extra = (
            "--disable-gpu-compositing",
            "--use-gl=angle",
            "--use-angle=swiftshader",
            "--enable-unsafe-swiftshader",
        )
    else:
        # Real Linux desktop GPU: keep hardware acceleration, allow SwiftShader fallback.
        extra = ("--enable-unsafe-swiftshader",)
    for flag in extra:
        if flag not in flags:
            flags = f"{flags} {flag}".strip()
    os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = flags

from src.app import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
