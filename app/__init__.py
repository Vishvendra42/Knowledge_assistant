import os
import sys

# macOS: torch and faiss-cpu each bundle their own OpenMP runtime (libomp.dylib). When both start
# thread pools in one process, the second aborts ("OMP: Error #15") or segfaults; we reproduced this
# during ingestion. Single-threaded OpenMP avoids it and costs little (~200 chunks/s embedding on a
# laptop). It must be set before torch/faiss are imported, which is why it lives in the package
# __init__. The Docker image (Linux) doesn't set it; if you ever see OMP Error #15 there, set
# OMP_NUM_THREADS=1 in .env.
if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
