#!/bin/sh
set -eu

script_directory=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
sandbox=${1:-/tmp/vulnscan-sandbox}

if [ -e "$sandbox" ]; then
    echo "Refusing to overwrite existing path: $sandbox" >&2
    exit 1
fi

mkdir -p "$sandbox"
git -C "$sandbox" init --quiet
git -C "$sandbox" config user.name "Vulnscan Test"
git -C "$sandbox" config user.email "vulnscan@example.test"

cp "$script_directory/fixtures/CleanSample.java" "$sandbox/CleanSample.java"
git -C "$sandbox" add CleanSample.java
git -C "$sandbox" commit --quiet -m "Add confirmed clean baseline"

cp "$script_directory/fixtures/VulnerableSample.java" "$sandbox/VulnerableSample.java"
git -C "$sandbox" add VulnerableSample.java
git -C "$sandbox" commit --quiet -m "Add controlled vulnerable method"

echo "Sandbox created: $sandbox"
echo "Base SHA: $(git -C "$sandbox" rev-parse HEAD~1)"
echo "Head SHA: $(git -C "$sandbox" rev-parse HEAD)"
