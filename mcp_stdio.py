"""Start the local stdio server without depending on the client's cwd."""
from pathlib import Path
import os
import sys


def main():
    here = Path(__file__).resolve().parent
    os.environ['OPENBLAS_NUM_THREADS'] = '2'
    sys.path.insert(0,str(here))
    from starweave.mcp_server import main as serve
    serve()


if __name__ == '__main__':
    main()
