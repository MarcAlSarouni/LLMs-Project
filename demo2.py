"""
Demo part 2: Quiz Master -> Grader across two turns (the quiz is restored from the MemorySaver
checkpoint), the input guardrail, the academic-integrity refusal, long-term memory of scores,
checkpoint history and thread isolation.  Part 1 is demo1.py.

    python demo2.py          (add --step to pause before each turn)
"""

import sys

from demo import part2

if __name__ == "__main__":
    part2(step="--step" in sys.argv)
