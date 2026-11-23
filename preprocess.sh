#!/bin/bash
set -euo pipefail

prevuser=$1
prevcycle=$2
myuser=$3

scratch="/scratch/wjalal/chord"
projects="$HOME/.claude/projects"
src="$scratch/-home-$prevuser-chord-$prevcycle"
dest="$projects/-home-$myuser-chord"

git pull

if [ ! -d "$src" ]; then
    echo "Source not found: $src" >&2
    exit 1
fi

rm -rf "$dest"
cp -r "$src" "$dest"
