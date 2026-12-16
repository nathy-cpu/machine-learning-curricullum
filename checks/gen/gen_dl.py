#!/usr/bin/env python3
"""Generate the deep-learning answer keys (projects 04-03, 05-01..05-03, 06-03, 07-01..07-04).

Run from the project root:   python3 -I checks/gen/gen_dl.py
Writes checks/<project-id>_<topic>.txt. Every expected value is self-verified first (central
finite differences in float64, second implementations, adjoint identities); any failed
self-check raises and no further files are written.
"""
import os
import sys

sys.dont_write_bytecode = True  # keep checks/gen free of __pycache__
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir from sys.path

import gen_dl_common  # noqa: E402
import gen_dl_c04_c06  # noqa: E402
import gen_dl_c07  # noqa: E402


def main():
    gen_dl_c04_c06.generate()
    gen_dl_c07.generate()
    for name, size in gen_dl_common.WRITTEN:
        print(f"wrote checks/{name} ({size} bytes)")
    print(f"{len(gen_dl_common.WRITTEN)} files, all self-checks passed")


if __name__ == "__main__":
    main()
