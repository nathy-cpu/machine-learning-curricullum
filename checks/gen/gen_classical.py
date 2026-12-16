"""Generate the answer keys for the classical-ML projects (01-01 .. 03-04, 04-01 gemm, 04-02,
09-01, 09-02 edit distance).

Run from the project root:   python3 -I checks/gen/gen_classical.py
Writes checks/<project-id>_<topic>.txt. Every value is self-verified (finite differences in float64,
independent second implementations) before it is written; any failure raises and nothing more is
written.
"""

import os
import sys

sys.dont_write_bytecode = True  # keep checks/gen free of __pycache__ entries for these modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I does not add the script dir

import gen_classical_common as common  # noqa: E402
import gen_classical_c01  # noqa: E402
import gen_classical_c02  # noqa: E402
import gen_classical_c03  # noqa: E402
import gen_classical_misc  # noqa: E402


def main():
    gen_classical_c01.generate()
    gen_classical_c02.generate()
    gen_classical_c03.generate()
    gen_classical_misc.generate()
    for name, size in common.WRITTEN:
        print("wrote checks/%s (%d bytes)" % (name, size))
    print("all %d classical checks passed self-verification" % len(common.WRITTEN))


if __name__ == "__main__":
    main()
