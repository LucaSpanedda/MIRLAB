#!/usr/bin/env python3
"""MIRLAB — terminal menu (the app window is: python3 -m mirlab).

Run with: python3 main.py
Each analysis opens its plot in the default browser.
"""

import os
import shutil
import subprocess
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".aiff", ".aif", ".ogg", ".m4a")
SKIP_DIRS = {".git", "build", "mirlab.egg-info", "__pycache__", "mirlab"}

# ==============================================================================
# TERMINAL STYLING (ANSI escapes, stdlib only — degrades to plain text when
# stdout isn't a terminal, e.g. piped output or a log file)
# ==============================================================================

USE_COLOR = sys.stdout.isatty()


def _style(text, code):
    return f"\033[{code}m{text}\033[0m" if USE_COLOR else text


def bold(text):
    return _style(text, "1")


def dim(text):
    return _style(text, "2")


def accent(text):
    return _style(text, "36")  # cyan


def term_width(default=72):
    return max(40, min(shutil.get_terminal_size((default, 20)).columns, default))


def print_banner(subtitle):
    width = term_width()
    title = "MIRLAB"
    print()
    print(accent("┌" + "─" * (width - 2) + "┐"))
    pad_total = width - 2 - len(title)
    left = pad_total // 2
    print(accent("│") + " " * left + bold(title) + " " * (pad_total - left) + accent("│"))
    sub_pad_total = width - 2 - len(subtitle)
    sleft = sub_pad_total // 2
    print(accent("│") + " " * sleft + dim(subtitle) + " " * (sub_pad_total - sleft) + accent("│"))
    print(accent("└" + "─" * (width - 2) + "┘"))


def section(title):
    width = term_width()
    label = f" {title} "
    fill = max(0, width - len(label))
    print()
    print(accent(label + "─" * fill))


# ==============================================================================
# ANALYSIS NAMES & GROUPING (NAME / CATEGORY / PARAMS declared in each module)
# ==============================================================================

from mirlab import registry

ANALYSES = {a["id"]: a for a in registry.discover()}


def display_name(module_name):
    return ANALYSES[module_name]["name"] if module_name in ANALYSES else module_name.replace('_', ' ').title()


def grouped_modules(modules):
    groups = []
    for mod in modules:
        cat = ANALYSES[mod]["category"] if mod in ANALYSES else registry.DEFAULT_CATEGORY
        if not groups or groups[-1][0] != cat:
            groups.append((cat, []))
        groups[-1][1].append(mod)
    return groups


# ==============================================================================
# FILE / ANALYSIS SELECTION
# ==============================================================================

def find_audio_files(root):
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        for name in filenames:
            if name.lower().endswith(AUDIO_EXTENSIONS):
                found.append(os.path.relpath(os.path.join(dirpath, name), root))
    return sorted(found)


def choose_audio_file():
    files = find_audio_files(ROOT_DIR)

    section("Select an audio file")
    print()
    if files:
        for i, f in enumerate(files, 1):
            print(f"  {dim(f'{i:>2}.')} {f}")
        custom_index = len(files) + 1
        print(f"  {dim(f'{custom_index:>2}.')} {dim('Enter a custom file path')}")
    else:
        print(dim("  No audio files found under this folder."))
        custom_index = 1
        print(f"  {dim(f'{custom_index:>2}.')} {dim('Enter a custom file path')}")

    while True:
        raw = input(f"\n{accent('>')} ").strip()
        if raw.isdigit() and 1 <= int(raw) <= custom_index:
            choice = int(raw)
            if files and choice <= len(files):
                return os.path.join(ROOT_DIR, files[choice - 1])
            break
        print("Please enter a valid number.")

    while True:
        path = input("Path to audio file: ").strip().strip('"')
        if os.path.isfile(path):
            return path
        print("File not found, try again.")


def list_analysis_modules():
    return list(ANALYSES)


def choose_analysis(modules):
    groups = grouped_modules(modules)

    section("Select an analysis")
    flat = []
    for cat_name, mods in groups:
        print(f"\n  {bold(cat_name)}")
        for mod in mods:
            flat.append(mod)
            print(f"   {dim(f'{len(flat):>2}.')} {display_name(mod)}")
    print(f"\n   {dim(' 0.')} {dim('Exit')}")

    while True:
        raw = input(f"\n{accent('>')} ").strip()
        if raw == "0":
            return None
        if raw.isdigit() and 1 <= int(raw) <= len(flat):
            return flat[int(raw) - 1]
        print(f"Please enter a number between 0 and {len(flat)}.")


# ==============================================================================
# PER-ANALYSIS INTERACTIVE PARAMETERS
# ==============================================================================

def prompt_sample_range():
    print()
    print(dim("  Sample range for the scope view (in samples). Enter for the whole file (first 20000 samples)."))
    raw = input(f"  Range, e.g. {dim('200-1000')} (or just the first sample): ").strip()
    if not raw:
        return []

    start_s, _, end_s = raw.partition("-")
    start_s, end_s = start_s.strip() or "0", end_s.strip()

    if not end_s:
        end_s = input("  Last sample: ").strip()
    if not end_s:
        try:
            end_s = str(int(float(start_s)) + 200)
        except ValueError:
            end_s = "200"

    return [start_s, end_s]


EXTRA_ARGS_PROMPTS = {
    "sample_zoom": prompt_sample_range,
}


def run_analysis(module_name, audio_path):
    prompt_fn = EXTRA_ARGS_PROMPTS.get(module_name)
    extra_args = prompt_fn() if prompt_fn else []

    print(f"\n{dim('Running')} {bold(display_name(module_name))} {dim('on')} "
          f"{os.path.basename(audio_path)}{dim('...')}\n")
    subprocess.run(
        [sys.executable, "-m", f"mirlab.analysis.{module_name}", audio_path, *extra_args],
        cwd=ROOT_DIR,
    )


def main():
    print_banner("terminal audio analysis toolkit")

    audio_path = choose_audio_file()
    print(f"\n{dim('Selected file:')} {audio_path}")

    modules = list_analysis_modules()
    if not modules:
        print("No analysis modules found in mirlab/analysis.")
        sys.exit(1)

    while True:
        module_name = choose_analysis(modules)
        if module_name is None:
            print(f"\n{dim('Goodbye.')}")
            break
        run_analysis(module_name, audio_path)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print(f"\n{dim('Goodbye.')}")
