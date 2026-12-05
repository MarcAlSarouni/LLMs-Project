"""
Demo part 1: the graph structure, the Tutor -> Reviewer path with the RAG, BPE and calculator tools,
all message types, and the checkpointed state.  Part 2 is demo2.py.

    python demo1.py          (add --step to pause before each turn)
"""

import sys

from demo import part1

if __name__ == "__main__":
    part1(step="--step" in sys.argv)
