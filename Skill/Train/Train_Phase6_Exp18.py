"""Phase 6, Experiment 18: two-jaw milestone-reward DPPO."""

import sys

from Train_DPPO_Corrected import main


if __name__ == "__main__":
    # Keep the externally visible entry point and experiment identity fixed.
    sys.argv.extend(["--phase", "6", "--exp", "18"])
    main()
