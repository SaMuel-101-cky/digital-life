"""Compatibility entry: install the complete current LiveTalking timing patch."""
import sys
try:
    from .apply_patches import main
except ImportError:
    from apply_patches import main

if __name__ == "__main__":
    # Use --local-root rather than the old upstream-checkout positional argument.
    sys.argv.extend(["--models", "LiveTalking"])
    main()
