import os
import json
from datetime import datetime

MANIFEST_PATH = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'ingestion_manifest.json')

def _load_manifest():
    if not os.path.exists(MANIFEST_PATH):
        return {}
    try:
        with open(MANIFEST_PATH, 'r') as f:
            return json.load(f)
    except (IOError, json.JSONDecodeError):
        return {}

def _save_manifest(manifest):
    with open(MANIFEST_PATH, 'w') as f:
        json.dump(manifest, f, indent=4)

def is_file_processed(file_path):
    manifest = _load_manifest()
    if file_path not in manifest:
        return False
    
    last_processed_time = datetime.fromisoformat(manifest[file_path])
    last_modified_time = datetime.fromtimestamp(os.path.getmtime(file_path))
    
    return last_modified_time <= last_processed_time

def mark_file_as_processed(file_path):
    manifest = _load_manifest()
    manifest[file_path] = datetime.now().isoformat()
    _save_manifest(manifest)

def get_unprocessed_files(directory):
    unprocessed = []
    for root, _, files in os.walk(directory):
        for file in files:
            if file.lower().endswith('.pdf'):
                path = os.path.join(root, file)
                if not is_file_processed(path):
                    unprocessed.append(path)
    return unprocessed
