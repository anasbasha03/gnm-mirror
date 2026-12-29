"""GNM particle mirror."""
import os

# Both are read when the libraries load, so they are set before anything else is imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")      # without this some webcams take many seconds to open
