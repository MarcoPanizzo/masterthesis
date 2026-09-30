import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path


def print_entries(args: argparse.Namespace) -> None:
    dataset_names = {
        "simple": ("megavul_simple.json",),
        "full": ("megavul.json",),
        "both": ("megavul_simple.json", "megavul.json"),
    }
    data_directory = Path(__file__).resolve().parent

    for filename in dataset_names[args.file]:
        json_path = data_directory / filename
        with json_path.open(encoding="utf-8") as file:
            entries = json.load(file)

        entries_to_print = entries if args.count is None else entries[: args.count]
        print(f"\n{'#' * 80}\n{filename}\n{'#' * 80}")
        for index, entry in enumerate(entries_to_print):
            if index:
                print("\n" + "=" * 80 + "\n")
            print(f"Entry {index}")
            print(json.dumps(entry, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pretty-print entries from the MegaVul JSON files."
    )
    parser.add_argument(
        "--file",
        choices=("simple", "full", "both"),
        default="both",
        help="which dataset to read (default: both)",
    )
    parser.add_argument(
        "count",
        nargs="?",
        type=int,
        help="number of entries to print from each selected dataset",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="write the output to this text file instead of the terminal",
    )
    args = parser.parse_args()

    if args.count is not None and args.count < 0:
        parser.error("count must be zero or greater")

    if args.output is None:
        print_entries(args)
    else:
        with args.output.open("w", encoding="utf-8") as file:
            with redirect_stdout(file):
                print_entries(args)


if __name__ == "__main__":
    main()
