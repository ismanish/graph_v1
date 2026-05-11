#!/usr/bin/env python3
"""
Utility to trim large JSON files to a manageable size.

Usage:
    python trim_json.py [max_entries]

Steps:
    1. Select a folder from data/intermediate/
    2. Select a JSON file from that folder
    3. File is trimmed to max_entries (default: 200)

Examples:
    python trim_json.py        # Interactive mode, default 200 entries
    python trim_json.py 50     # Interactive mode, 50 entries
"""

import json
import sys
from pathlib import Path

BASE_DIR = Path("data/intermediate")


def find_folders() -> list:
    """Find all subfolders in the intermediate directory."""
    if not BASE_DIR.exists():
        return []
    # Get immediate subdirectories (deal folders)
    return sorted([d for d in BASE_DIR.iterdir() if d.is_dir()])


def find_json_files_in_folder(folder: Path) -> list:
    """Find all JSON files in a folder (recursively)."""
    return sorted(folder.rglob("*.json"))


def select_folder(folders: list) -> Path:
    """Display menu and let user select a folder."""
    print("\n=== Available Folders ===\n")
    
    for i, f in enumerate(folders, 1):
        # Count JSON files in folder
        json_count = len(list(f.rglob("*.json")))
        print(f"  {i}. {f.name} ({json_count} JSON files)")
    
    print()
    while True:
        try:
            choice = input("Select folder number (or 'q' to quit): ").strip()
            if choice.lower() == 'q':
                sys.exit(0)
            idx = int(choice) - 1
            if 0 <= idx < len(folders):
                return folders[idx]
            print("Invalid selection, try again.")
        except ValueError:
            print("Please enter a number.")


def select_file(json_files: list) -> Path:
    """Display menu and let user select a file."""
    print("\n=== Available JSON Files ===\n")
    
    for i, f in enumerate(json_files, 1):
        # Show relative path and file size
        size_kb = f.stat().st_size / 1024
        size_str = f"{size_kb:.1f} KB" if size_kb < 1024 else f"{size_kb/1024:.1f} MB"
        # Show just the parent folder + filename
        display_name = f"{f.parent.name}/{f.name}"
        print(f"  {i}. {display_name} ({size_str})")
    
    print()
    while True:
        try:
            choice = input("Select file number (or 'q' to quit): ").strip()
            if choice.lower() == 'q':
                sys.exit(0)
            idx = int(choice) - 1
            if 0 <= idx < len(json_files):
                return json_files[idx]
            print("Invalid selection, try again.")
        except ValueError:
            print("Please enter a number.")


def trim_json(input_path: str, max_entries: int = 200) -> str:
    """
    Read a JSON file and create a trimmed version with max_entries items.
    
    Args:
        input_path: Path to the JSON file
        max_entries: Maximum number of entries to keep (default: 200)
    
    Returns:
        Path to the trimmed output file
    """
    input_path = Path(input_path)
    
    if not input_path.exists():
        raise FileNotFoundError(f"File not found: {input_path}")
    
    # Read the JSON file
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Determine original size
    if isinstance(data, list):
        original_count = len(data)
        trimmed_data = data[:max_entries]
        trimmed_count = len(trimmed_data)
    elif isinstance(data, dict):
        original_count = len(data)
        # For dicts, take first max_entries keys
        keys = list(data.keys())[:max_entries]
        trimmed_data = {k: data[k] for k in keys}
        trimmed_count = len(trimmed_data)
    else:
        print(f"JSON is a scalar value, nothing to trim")
        return str(input_path)
    
    # Create output filename
    output_path = input_path.parent / f"{input_path.stem}_trimmed{input_path.suffix}"
    
    # Write trimmed JSON
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(trimmed_data, f, indent=2, ensure_ascii=False)
    
    # Print summary
    print(f"Original: {original_count} entries")
    print(f"Trimmed:  {trimmed_count} entries")
    print(f"Output:   {output_path}")
    
    return str(output_path)


if __name__ == "__main__":
    # Get max_entries from command line or use default
    max_entries = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    
    # Step 1: Find and select folder
    folders = find_folders()
    
    if not folders:
        print(f"No folders found in {BASE_DIR}/")
        sys.exit(1)
    
    selected_folder = select_folder(folders)
    
    # Step 2: Find and select JSON file in that folder
    json_files = find_json_files_in_folder(selected_folder)
    
    if not json_files:
        print(f"No JSON files found in {selected_folder.name}/")
        sys.exit(1)
    
    selected_file = select_file(json_files)
    
    # Step 3: Trim the file
    print(f"\nTrimming to {max_entries} entries...")
    
    try:
        trim_json(str(selected_file), max_entries)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
