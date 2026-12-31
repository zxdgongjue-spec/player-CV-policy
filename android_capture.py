"""Capture one PNG from an explicitly authorized Android device."""
from io import BytesIO
from pathlib import Path
import os
import shutil
import subprocess
from PIL import Image


def executable(explicit=None):
    if explicit:
        return str(Path(explicit).resolve())
    found = shutil.which('adb')
    if found:
        return found
    for root in (Path.cwd(),Path.cwd().parent,Path('platform-tools'),Path('../platform-tools'),
                 Path(os.getenv('LOCALAPPDATA','.'))/'Android/Sdk/platform-tools'):
        if (root/'adb.exe').is_file():
            return str((root/'adb.exe').resolve())
    raise FileNotFoundError('ADB not found. Specify --adb-path or install Android SDK Platform-Tools.')


def command(adb,*args):
    try:
        p = subprocess.run([adb,*args],capture_output=True,timeout=20)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("ADB timed out after 20 seconds") from exc
    if p.returncode:
        raise RuntimeError(p.stderr.decode(errors='replace').strip() or 'ADB command failed')
    return p.stdout


def devices(adb):
    result = {}
    for line in command(adb,'devices').decode(errors='replace').splitlines():
        if '\t' in line:
            serial,state = line.split('\t',1)
            result[serial] = state.strip()
    return result


def capture(output, serial=None, adb_path=None):
    adb = executable(adb_path)
    available = devices(adb)
    if serial is None and len(available)==1:
        serial = next(iter(available))
    if not serial or available.get(serial)!='device':
        raise RuntimeError(f'Choose one authorized device with --serial. Devices: {available}')
    raw = command(adb,'-s',serial,'exec-out','screencap','-p')
    if not raw.startswith(b'\x89PNG\r\n\x1a\n'):
        raise ValueError('ADB did not return a PNG')
    with Image.open(BytesIO(raw)) as im:
        im.load()
        if im.width<=im.height:
            raise ValueError('Open the game in landscape mode first')
        if im.convert('L').getextrema()[1]<10:
            raise ValueError('Black screen returned. Check screen capture availability.')
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_bytes(raw)
    return output


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--adb-path')
    args = parser.parse_args()
    try:
        print(devices(executable(args.adb_path)))
    except (OSError, RuntimeError) as exc:
        parser.error(str(exc))
