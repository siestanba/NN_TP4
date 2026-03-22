from collections import Counter
from pathlib import Path

from PIL import Image


def inspect_split(split_dir):
    ext_counts = Counter()
    size_counts = Counter()
    bad_files = []
    total_files = 0

    for path in split_dir.iterdir():
        if not path.is_file():
            continue

        total_files += 1
        suffix = path.suffix.lower() if path.suffix else "<no_ext>"
        ext_counts[suffix] += 1

        try:
            with Image.open(path) as image:
                size_counts[image.size] += 1
        except Exception as error:
            bad_files.append((path.name, str(error)))

    return total_files, ext_counts, size_counts, bad_files


def print_report(split_name, split_dir):
    total_files, ext_counts, size_counts, bad_files = inspect_split(split_dir)

    print(f"\n=== {split_name.upper()} ===")
    print(f"Path: {split_dir}")
    print(f"Total files: {total_files}")

    print("Extensions:")
    for ext, count in ext_counts.most_common():
        print(f"  {ext}: {count}")

    print(f"Unique image sizes: {len(size_counts)}")
    print("Top 10 sizes:")
    for (width, height), count in size_counts.most_common(10):
        print(f"  {width}x{height}: {count}")

    print(f"Unreadable/corrupted files: {len(bad_files)}")
    for name, error in bad_files[:20]:
        print(f"  - {name} | {error}")


def main():
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "data"

    print_report("train", data_dir / "train")
    print_report("test", data_dir / "test")


if __name__ == "__main__":
    main()
