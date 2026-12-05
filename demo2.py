"""Demo part 2: quiz and grading, safeguards, memory. Usage: python demo2.py [--step]"""

import sys

from demo import part2

if __name__ == "__main__":
    part2(step="--step" in sys.argv)
