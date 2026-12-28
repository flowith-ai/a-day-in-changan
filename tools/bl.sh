#!/bin/zsh
# Run a Blender script: tools/bl.sh script.py [arguments ...]
# Set BLENDER if Blender is not in the usual place.
cd "$(dirname "$0")/.." || exit 1
B=${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}
[ -x "$B" ] || B=$(command -v blender) || { echo "Blender not found. Set BLENDER to its path."; exit 1; }
s=$1; shift
PYTHONPATH="$PWD/lib:$PWD/scene:$PWD/walk" "$B" -b --factory-startup --python-use-system-env --python-exit-code 1 --python "$s" -- "$@" 2>&1 |
  grep --line-buffered -v -E '^(Fra:|Saved:|Time:|Blender quit|[[:space:]]*$)|Read prefs|Remaining|\| Saved:'
exit ${pipestatus[1]}
