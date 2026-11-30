"""Run Orlando Xie's (ox2) DuETT reproduction example.

Paper: DuETT: Dual Event Time Transformer for Electronic Health Records.
https://proceedings.mlr.press/v219/labach23a.html
Usage: python examples/my_replication.py --synthetic --tiny --device cpu
"""

from physionet2012_mortality_duett import main

if __name__ == "__main__":
    main()
