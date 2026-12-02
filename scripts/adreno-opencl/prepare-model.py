import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import urllib.error
import urllib.request

import demo


def main():
    parser = argparse.ArgumentParser(description='Register the exact Gemma GGUF in this checkout\'s isolated model store.')
    parser.add_argument('--gguf', type=Path, required=True)
    parser.add_argument('--port', type=int, default=11440)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error('--port must be between 1024 and 65535')
    demo.ensure_free_port(args.port)
    source = args.gguf.resolve(strict=True)
    if source.stat().st_size != 2841481184 or demo.file_hash(source) != demo.MODEL_HASH:
        raise RuntimeError('GGUF size/SHA256 does not match the verified Gemma 4 E2B Q4_0 model')
    binary = demo.ROOT / 'ollama-opencl.exe'
    if not binary.is_file() or demo.pe_machine(binary) != 0xAA64:
        raise RuntimeError('Build the ARM64 patched binary first')
    blob = demo.ROOT / 'models' / 'blobs' / ('sha256-' + demo.MODEL_HASH)
    blob.parent.mkdir(parents=True, exist_ok=True)
    if blob.exists():
        if blob.stat().st_size != 2841481184 or demo.file_hash(blob) != demo.MODEL_HASH:
            raise RuntimeError('Existing isolated blob has invalid data; refusing to overwrite it')
        storage = 'existing verified blob'
    else:
        try:
            os.link(source, blob)
            storage = 'hard link'
        except OSError:
            temporary = blob.with_suffix('.importing')
            if temporary.exists():
                raise RuntimeError(f'An unfinished import exists: {temporary}')
            try:
                shutil.copyfile(source, temporary)
                if demo.file_hash(temporary) != demo.MODEL_HASH:
                    raise RuntimeError('Copied GGUF failed integrity verification')
                temporary.replace(blob)
            finally:
                if temporary.exists():
                    temporary.unlink()
            storage = 'verified file copy'
    print(f'Model storage: {storage}; original GGUF was not modified', flush=True)
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f'http://127.0.0.1:{args.port}'
    log_path = demo.ROOT / 'model-setup.log'
    demo.ensure_free_port(args.port)
    with log_path.open('w', encoding='utf-8') as output:
        process = subprocess.Popen(
            [str(binary), 'serve'], cwd=demo.ROOT, env=demo.environment(args.port),
            stdout=output, stderr=output,
        )
        try:
            for attempt in range(90):
                if process.poll() is not None:
                    raise RuntimeError(f'Server exited; inspect {log_path}')
                try:
                    demo.api(client, base, '/api/version', timeout=2)
                    break
                except (OSError, urllib.error.URLError):
                    time.sleep(1)
            else:
                raise RuntimeError('Server readiness timed out')
            request = {
                'model': demo.MODEL,
                'files': {'gemma-4-E2B-it-Q4_0.gguf': 'sha256:' + demo.MODEL_HASH},
                'parameters': {'stop': ['<turn|>']},
                'stream': False,
            }
            created = demo.api(client, base, '/api/create', request)
            if created.get('status') != 'success':
                raise RuntimeError(f'Model registration failed: {created}')
            tags = demo.api(client, base, '/api/tags')
            if not any(model['name'] == demo.MODEL + ':latest' for model in tags['models']):
                raise RuntimeError('Registered model is missing from /api/tags')
            report = {'gguf': str(source), 'sha256': demo.MODEL_HASH, 'storage': storage, 'create': created, 'tags': tags}
            (demo.ROOT / 'model-setup.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
            print(f'PASS: {demo.MODEL} registered via the branch API in {demo.ROOT / "models"}', flush=True)
        finally:
            demo.stop_owned_process(process)


if __name__ == '__main__':
    main()
