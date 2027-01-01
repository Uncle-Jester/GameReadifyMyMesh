"""Download published weights and verify the exact locally tested bytes."""
import hashlib
import json
from pathlib import Path
import urllib.request

root=Path(__file__).resolve().parents[1]
for record in json.loads((root/'rocm/checkpoints.json').read_text()):
    path=root/record['path']
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        partial=path.with_suffix(path.suffix+'.partial')
        urllib.request.urlretrieve(record['url'],partial)
        with partial.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
        if digest != record['sha256']: raise RuntimeError(f'Checkpoint checksum mismatch: {partial}')
        partial.rename(path)
    with path.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    if digest != record['sha256']: raise RuntimeError(f'Existing checkpoint differs; refusing to overwrite: {path}')
    print('Verified',path)
