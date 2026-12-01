"""One-command reproduction of all required figures and the explained extension."""
from pathlib import Path
import argparse
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('outputs'))
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parent
    chunks = []
    for script, options in [('main.py', ['--completed']), ('extension.py', [])]:
        command = [sys.executable, str(root/script), '--out', str(out), *options]
        completed = subprocess.run(command, cwd=root, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True)
        chunks.append(f'COMMAND: python {script} {" ".join(options)}\n{completed.stdout}')
        print(completed.stdout, end='')
        (out/'run_log.txt').write_text('\n'.join(chunks), encoding='utf-8')
        if completed.returncode:
            raise SystemExit(completed.returncode)


if __name__ == '__main__':
    main()
