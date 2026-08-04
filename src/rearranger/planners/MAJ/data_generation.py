"""MAJ uses the exact state-value dataset generator shared with BARG."""

from rearranger.planners.BARG.data_generation import build_parser, generate_dataset, main

__all__ = ["build_parser", "generate_dataset", "main"]


if __name__ == "__main__":
    main()

