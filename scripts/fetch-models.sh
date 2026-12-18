#!/usr/bin/env sh
# Downloads LibreFace 2.0's ONNX models from its official NuGet package into ./models
# (about 90 MB). The MediaPipe face models are already in the repo.
# LibreFace is (c) University of Southern California, USC research licence:
# educational, research and non-profit use only. See models/README.md.
set -eu
root="$(cd "$(dirname "$0")/.." && pwd)"
models="$root/models"
url="https://api.nuget.org/v3-flatcontainer/libreface/2.0.0/libreface.2.0.0.nupkg"
sha="d4bde57213078f4e0f3fda2029e2cd5a340beccfac90a2676686c7b625ac0a53"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
echo "Downloading LibreFace 2.0.0 from nuget.org ..."
curl -fsSL -o "$tmp/lf.zip" "$url"
echo "$sha  $tmp/lf.zip" | sha256sum -c - >/dev/null
mkdir -p "$tmp/x" "$models"
unzip -q "$tmp/lf.zip" -d "$tmp/x"
cp "$tmp"/x/contentFiles/any/any/*.onnx "$models/"
cp "$tmp/x/LICENSE.txt" "$models/LibreFace-LICENSE.txt"
echo "Done:"; ls -la "$models"/*.onnx
