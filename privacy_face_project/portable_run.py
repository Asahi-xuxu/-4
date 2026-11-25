"""Console-free launcher used by the Windows portable build."""

from __future__ import annotations

import os
import runpy
import sys
import traceback
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH = LOG_DIR / "portable_app.log"


def main() -> None:
    with LOG_PATH.open("a", encoding="utf-8", buffering=1) as log:
        log.write(f"\n[{datetime.now():%Y-%m-%d %H:%M:%S}] Starting application\n")
        log.flush()
        try:
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            sys.stdout = log
            sys.stderr = log
            os.chdir(ROOT)
            runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
        except BaseException:
            traceback.print_exc(file=log)
            log.flush()
            raise


if __name__ == "__main__":
    main()
