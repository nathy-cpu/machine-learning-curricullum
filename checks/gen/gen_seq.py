"""Answer-key generator for 08-dl-sequence-models (projects 08-01 .. 08-05).

Run from the project root:  python3 -I checks/gen/gen_seq.py
Writes checks/08-0x_*.txt. Every gradient is checked against central finite differences in
float64 and forward results against an independent second implementation; any failed self-check
raises an AssertionError and no further files are written.
"""
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gen_seq_0801  # noqa: E402
import gen_seq_0802  # noqa: E402
import gen_seq_0803  # noqa: E402
import gen_seq_0804  # noqa: E402
import gen_seq_0805  # noqa: E402


def main():
    only = sys.argv[1:]
    mods = {"0801": gen_seq_0801, "0802": gen_seq_0802, "0803": gen_seq_0803,
            "0804": gen_seq_0804, "0805": gen_seq_0805}
    for k, m in mods.items():
        if only and k not in only:
            continue
        m.generate()
    print("all 08-xx self-checks passed")


if __name__ == "__main__":
    main()
