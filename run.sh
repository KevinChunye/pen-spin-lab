#!/usr/bin/env bash
# One command to fetch, build and run the pen-spinning test. No GPU, dataset or Git LFS needed.
#   ./run.sh                          128 drops with the original 365-byte policy
#   ./run.sh readable.py              the same test with the readable version
#   ./run.sh --view --trials 1        watch one drop in a 3D window
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
ext="$here/external"
test_dir="$ext/beating-neural-nets/unitree"
py="$here/.venv/bin/python"

fetch() {  # folder, address, commit
  [ -d "$ext/$1/.git" ] && return
  git init -q "$ext/$1"
  git -C "$ext/$1" fetch -q --depth 1 "$2" "$3"
  # Skip Git LFS, even if git is set up for it but git-lfs is not installed.
  git -C "$ext/$1" -c filter.lfs.required=false -c filter.lfs.process= -c filter.lfs.smudge= \
    checkout -q FETCH_HEAD
}

if [ ! -x "$py" ]; then
  "${PYTHON:-python3}" -m venv "$here/.venv"
fi
"$py" -m pip install -q numpy==2.2.6 mujoco==3.15.0 usd-core==26.11
fetch beating-neural-nets https://github.com/Trinkle23897/beating-neural-nets.git 534a76f5f96d96003623579c8688f964e093af1e
fetch unitree_dex5s_pen_spin https://github.com/unitreerobotics/unitree_dex5s_pen_spin.git 3f11f6ecd60caf33df4acaa15f22f1a0933143ef

if [ ! -f "$here/scene.npz" ]; then
  "$py" "$here/rebuild_scene.py" "$ext/unitree_dex5s_pen_spin" "$here/scene.npz"
fi
cp "$here/scene.npz" "$test_dir/scene.npz"

# The 3D window needs MuJoCo's own launcher on a Mac.
case "$(uname) $*" in
  Darwin*--view*) py="$here/.venv/bin/mjpython" ;;
esac
exec "$py" "$test_dir/eval.py" "$@"
