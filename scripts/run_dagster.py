#!/usr/bin/env python3
"""Launch the Dagster webserver for the ML pipeline.

Starts the Dagster development webserver with all assets, resources,
jobs, and schedules configured for the ML pipeline.

Usage:
    python scripts/run_dagster.py
    python scripts/run_dagster.py --port 3333
"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--port", type=int, default=3000, help="Webserver port (default: 3000)")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Webserver host")
    args = parser.parse_args()

    dagster_home = Path(__file__).parent.parent
    definitions_path = dagster_home / "dagster_pipeline" / "definitions.py"

    if not definitions_path.exists():
        logger.error("Dagster definitions not found at %s", definitions_path)
        logger.info("To use Dagster orchestration, install dagster: pip install dagster dagster-webserver")
        sys.exit(1)

    logger.info("Starting Dagster webserver on %s:%d", args.host, args.port)
    logger.info("Open http://%s:%d in your browser", args.host, args.port)

    subprocess.run(
        [
            sys.executable, "-m", "dagster", "dev",
            "-f", str(definitions_path),
            "--host", args.host,
            "--port", str(args.port),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
