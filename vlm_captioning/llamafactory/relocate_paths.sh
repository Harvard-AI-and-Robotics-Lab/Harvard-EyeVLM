#!/usr/bin/env bash
# Point the llamafactory scripts and configs at a new machine's data locations (in place).
#
#   bash vlm_captioning/llamafactory/relocate_paths.sh <new fundus_vlm dir> <new Clip_Fundus_224_Final dir>
#
# The committed paths are placeholders (/path/to/fundus_vlm, /path/to/Clip_Fundus_224_Final), e.g.
#   bash vlm_captioning/llamafactory/relocate_paths.sh /data/fundus_vlm /data/Clip_Fundus_224_Final
# Run it again with the old paths swapped in to undo.
set -euo pipefail
NEW_ROOT="${1:?usage: relocate_paths.sh <new fundus_vlm dir> <new Clip_Fundus_224_Final dir>}"
NEW_IMG="${2:?usage: relocate_paths.sh <new fundus_vlm dir> <new Clip_Fundus_224_Final dir>}"
OLD_ROOT="${OLD_ROOT:-/path/to/fundus_vlm}"
OLD_IMG="${OLD_IMG:-/path/to/Clip_Fundus_224_Final}"
HERE="$(cd "$(dirname "$0")" && pwd)"

mapfile -t files < <(grep -rlF -e "$OLD_ROOT" -e "$OLD_IMG" "$HERE" --include='*.py' --include='*.sh' --include='*.yaml' | grep -v '/relocate_paths.sh$')
sed -i -e "s|$OLD_ROOT|$NEW_ROOT|g" -e "s|$OLD_IMG|$NEW_IMG|g" "${files[@]}"
echo "rewrote ${#files[@]} files"
