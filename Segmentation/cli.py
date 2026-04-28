"""
Segmentation 模块的最小命令行入口。
"""

import argparse

from .smoke_test_pipeline import main as smoke_test_main


def main():
    parser = argparse.ArgumentParser(description="Organelle segmentation utilities")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run the built-in segmentation smoke test",
    )
    args = parser.parse_args()

    if args.smoke_test:
        smoke_test_main()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
