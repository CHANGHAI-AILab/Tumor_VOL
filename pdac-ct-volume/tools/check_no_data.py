"""Fail if the repository contains data, tables, identifiers or internal paths.

Policy: this repository holds code and documentation only. No patient data,
images, masks, model outputs, measurement results or spreadsheets/tables.

Usage: python tools/check_no_data.py            # scan the working tree
       python tools/check_no_data.py --staged   # scan files staged for commit
"""
import os
import re
import subprocess
import sys

ALLOWED_FILES = {".gitignore", ".githooks/pre-commit", "LICENSE", "CITATION.cff", "README.md",
                 "environment.yml", "configs/weights.sha256", "configs/inference_information.json",
                 "configs/inference_instructions.txt", "configs/model_card.md"}
CODE = re.compile(r"(?:(?:scripts|tests|tools|pdac_volume)/[a-zA-Z_][a-zA-Z_0-9]*\.py|scripts/run_inference\.sh)")
BAD_CONTENT = [
    (re.compile(r"\b(?:QG|[A-Z])?\d{7,10}(?:_\d{8})?\b"), "hospital-ID-like number"),
    (re.compile(r"\b\d{8}_(?:19|20)\d{6}\b"), "ID_date file name"),
    (re.compile(r"PDAC-A\d{4}"), "study archive ID"),
    (re.compile(r"192\.168\.\d+\.\d+|\\\\[\w.]+\\|/data/|/home/\w+|\b[A-Z]:[\\/]", re.I), "internal host or path"),
    (re.compile(r"[一-鿿]"), "Chinese text (internal notes belong outside the repo)"),
    (re.compile(r"^\s*\|.*\|\s*$", re.M), "table"),
]
MAX_BYTES = 200_000
SELF = os.path.normpath("tools/check_no_data.py")


def files(staged: bool):
    if staged:
        out = subprocess.run(["git", "diff", "--cached", "--relative", "-z", "--name-only", "--diff-filter=ACMRT", "--", "."],
                             capture_output=True, text=True, check=True).stdout
        return [f for f in out.split('\0') if f]
    res = []
    for root, dirs, fs in os.walk("."):
        dirs[:] = [d for d in dirs if d not in {".git", "__pycache__", ".pytest_cache"}]
        res += [os.path.relpath(os.path.join(root, f)) for f in fs]
    return res


def main():
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    problems = []
    staged = "--staged" in sys.argv
    for f in files(staged):
        path = f.replace(os.sep, '/')
        if path not in ALLOWED_FILES and not CODE.fullmatch(path):
            problems.append(f"{f}: path not allowed (data/table/binary)")
            continue
        if staged:
            mode = subprocess.check_output(['git', 'ls-files', '-s', '--', path]).split()[0]
            if mode not in (b'100644', b'100755'):
                problems.append(f"{f}: not a regular file")
                continue
            size = int(subprocess.check_output(['git', 'cat-file', '-s', ':./' + path]))
        else:
            if os.path.islink(f):
                problems.append(f"{f}: symlink")
                continue
            size = os.path.getsize(f)
        if size > MAX_BYTES:
            problems.append(f"{f}: larger than {MAX_BYTES} bytes")
            continue
        if os.path.normpath(f) == SELF:
            continue
        if staged:
            data = subprocess.check_output(['git', 'show', ':./' + path])
        else:
            with open(f, 'rb') as stream:
                data = stream.read()
        text = data.decode('utf-8')
        if '\x00' in text:
            problems.append(f"{f}: binary content")
        if path == 'configs/weights.sha256':
            from verify_weights import REQUIRED, ARCHIVE
            lines = text.splitlines()
            names = {line[66:] for line in lines}
            if (len(lines) != len(names) or any(not re.fullmatch('[a-f0-9]{64}  .+', line) for line in lines)
                    or names not in (set(REQUIRED), set(REQUIRED + ARCHIVE))):
                problems.append(f"{f}: unexpected manifest entry")
        for rx, what in BAD_CONTENT:
            m = rx.search(text)
            if m:
                line = text[: m.start()].count("\n") + 1
                problems.append(f"{f}:{line}: {what}")
    if problems:
        print("Release check FAILED:\n  " + "\n  ".join(problems))
        sys.exit(1)
    print("Release check passed: code and documentation only.")


if __name__ == "__main__":
    main()
