#!/usr/bin/env python3
"""MIRLAB — terminal audio analysis toolkit.

Run with: python3 main.py
"""

import os
import subprocess
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
ANALYSIS_DIR = os.path.join(ROOT_DIR, "mirlab", "analysis")
AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".aiff", ".aif", ".ogg", ".m4a")
SKIP_DIRS = {".git", "build", "mirlab.egg-info", "__pycache__", "mirlab"}


def find_audio_files(root):
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        for name in filenames:
            if name.lower().endswith(AUDIO_EXTENSIONS):
                found.append(os.path.relpath(os.path.join(dirpath, name), root))
    return sorted(found)


def prompt_choice(prompt, count):
    while True:
        raw = input(prompt).strip()
        if raw.isdigit() and 1 <= int(raw) <= count:
            return int(raw)
        print(f"Please enter a number between 1 and {count}.")


def choose_audio_file():
    files = find_audio_files(ROOT_DIR)

    print("\n=== MIRLAB — Select an audio file ===\n")
    if files:
        for i, f in enumerate(files, 1):
            print(f"  {i}. {f}")
        custom_index = len(files) + 1
        print(f"  {custom_index}. Enter a custom file path")
    else:
        print("No audio files found under this folder.")
        custom_index = 1
        print(f"  {custom_index}. Enter a custom file path")

    choice = prompt_choice("\n> ", custom_index)

    if files and choice <= len(files):
        return os.path.join(ROOT_DIR, files[choice - 1])

    while True:
        path = input("Path to audio file: ").strip().strip('"')
        if os.path.isfile(path):
            return path
        print("File not found, try again.")


def list_analysis_modules():
    modules = sorted(
        f[:-3] for f in os.listdir(ANALYSIS_DIR)
        if f.endswith(".py") and f != "__init__.py"
    )
    return modules


def choose_analysis(modules):
    print("\n=== MIRLAB — Select an analysis ===\n")
    for i, mod in enumerate(modules, 1):
        print(f"  {i}. {mod.replace('_', ' ').title()}")
    print(f"  0. Exit")

    while True:
        raw = input("\n> ").strip()
        if raw == "0":
            return None
        if raw.isdigit() and 1 <= int(raw) <= len(modules):
            return modules[int(raw) - 1]
        print(f"Please enter a number between 0 and {len(modules)}.")


def run_analysis(module_name, audio_path):
    print(f"\nRunning '{module_name}' on {os.path.basename(audio_path)}...\n")
    subprocess.run(
        [sys.executable, "-m", f"mirlab.analysis.{module_name}", audio_path],
        cwd=ROOT_DIR,
    )


def main():
    audio_path = choose_audio_file()
    print(f"\nSelected file: {audio_path}")

    modules = list_analysis_modules()
    if not modules:
        print("No analysis modules found in mirlab/analysis.")
        sys.exit(1)

    while True:
        module_name = choose_analysis(modules)
        if module_name is None:
            print("\nGoodbye.")
            break
        run_analysis(module_name, audio_path)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nGoodbye.")
