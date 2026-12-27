#!/bin/bash
# Download the exported frames of one or more scenes and check them against manifests/<scene>.sha256.
#   ./fetch_data.sh viking_village san_miguel
# Each scene is a branch of its own (jetson_data_<scene>) with no history, so only the scenes asked for are
# downloaded: robot_lab 182 MB, sponza 224 MB, sun_temple 146 MB, viking_village 266 MB, san_miguel 785 MB.
# A scene that is already in data/ (also as symbolic links to a local copy) is only checked.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
URL=${URL:-$(git -C "$HERE" config --get remote.origin.url 2>/dev/null)}
[ -n "$URL" ] || { echo "set URL to the repository this folder was cloned from"; exit 1; }
mkdir -p "$HERE/data"
for s in "$@"; do
  [ -f "$HERE/manifests/$s.sha256" ] || { echo "$s: unknown scene"; exit 1; }
  if [ ! -d "$HERE/data/$s/quasar_frames" ] || [ ! -d "$HERE/data/$s/sel" ]; then
    tmp=$HERE/data/.fetch_$s
    rm -rf "$tmp"
    git clone --quiet --depth 1 --single-branch --branch "jetson_data_$s" "$URL" "$tmp" || { echo "$s: download failed"; exit 1; }
    rm -rf "$HERE/data/$s" && mv "$tmp/$s" "$HERE/data/$s" && rm -rf "$tmp"
  fi
  if (cd "$HERE/data/$s" && sha256sum --quiet -c "$HERE/manifests/$s.sha256"); then echo "$s: 1,619 files, checksums ok"
  else echo "$s: CHECKSUMS DO NOT MATCH"; exit 2; fi
done
