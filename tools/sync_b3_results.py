import modal
from pathlib import Path

def main():
    vol = modal.Volume.from_name("face-sr-runs-v2")
    base_remote = "deep_learning_face_sr/track_b_b3_v1"
    base_local = Path("runs/track_b_b3_v1")
    base_local.mkdir(parents=True, exist_ok=True)

    print("Listing remote files...")
    entries = list(vol.iterdir(base_remote, recursive=True))
    print(f"Total entries: {len(entries)}")

    # We want all .json files and resume_provenance / reports
    for entry in entries:
        if getattr(entry, "type", None) == "dir" or not (entry.path.endswith(".json") or entry.path.endswith(".jsonl")):
            continue
        rel_path = entry.path.replace(base_remote + "/", "")
        dest_file = base_local / rel_path
        dest_file.parent.mkdir(parents=True, exist_ok=True)
        if dest_file.exists() and dest_file.stat().st_size == entry.size:
            print(f"Skipping already downloaded: {rel_path}")
            continue

        print(f"Downloading {rel_path} ({entry.size} bytes)...")
        data = b"".join(vol.read_file(entry.path))
        dest_file.write_bytes(data)

    print("Sync complete!")

if __name__ == "__main__":
    main()
