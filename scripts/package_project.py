"""Archive les sources et livrables, sans venv, imports utilisateur ni caches."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='../CrowdWatch_Projet_Complet.zip')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    excluded = {'.venv', '__pycache__', '.pytest_cache', '.git', 'runs', 'build', 'dist'}
    files = [p for p in root.rglob('*') if p.is_file() and p.resolve() != output and
             not any(part in excluded or part.endswith('.egg-info') for part in p.relative_to(root).parts)]
    files = [p for p in files if p.suffix not in ('.pyc', '.zip') or p.name == 'exports.zip']
    manifest_path = root/'MANIFEST_SHA256.json'
    files = [p for p in files if p != manifest_path]
    manifest = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for p in sorted(files+[manifest_path]):
            archive.write(p, Path(root.name)/p.relative_to(root))
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
    print(f'{output.name} : {len(files)+1} fichiers, {output.stat().st_size/1024/1024:.2f} Mio')


if __name__ == '__main__':
    main()
