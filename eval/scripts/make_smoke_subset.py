import json
import sys


def main(src: str, dst: str, n: int) -> None:
    with open(src, encoding="utf-8") as f_in, open(dst, "w", encoding="utf-8") as f_out:
        written = 0
        for i, line in enumerate(f_in):
            if i >= n:
                break
            f_out.write(line if line.endswith("\n") else line + "\n")
            written += 1
    print(f"wrote {written} users -> {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
