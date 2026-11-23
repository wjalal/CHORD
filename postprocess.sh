#!/bin/bash
set -euo pipefail

myuser=$1
mycycle=$2

scratch="/scratch/wjalal/chord"
projects="$HOME/.claude/projects"
src="$projects/-home-$myuser-chord"
dest="$scratch/-home-$myuser-chord-$mycycle"

git add .
if ! git diff --cached --quiet; then
    git commit -m "$myuser; cycle $mycycle"
fi
git push

rm -rf "$dest"
cp -r "$src" "$dest"
