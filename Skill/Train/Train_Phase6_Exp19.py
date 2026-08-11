"""Phase 6, Experiment 19: two-jaw milestone DPPO with stronger BC anchor."""

import sys

from Train_DPPO_Corrected import main


if __name__ == "__main__":
    # Keep the externally visible entry point and experiment identity fixed.
    sys.argv.extend(["--phase", "6", "--exp", "19"])
    main()
