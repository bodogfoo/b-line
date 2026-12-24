#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
dest=$(xdg-user-dir DESKTOP)/Glimmer-B70.desktop
entry=$(cat <<EOF
[Desktop Entry]
Type=Application
Name=Glimmer B70 (B-Line v1.5.1 + Engram)
Comment=Start Muse Glimmer 1.5 30B on B-Line v1.5.1 (Abliterated + DeepSeek Engram L1 + Copy Lookup + 4 Slots + Vision + DBlaze-P8) on :8099
Exec=/usr/bin/konsole --hold -p tabtitle="Glimmer B70 (:8099)" -e "$PWD/start.sh" v150
Terminal=false
Icon=utilities-terminal
Categories=Development;
EOF
)
if [[ -e $dest && $(cat "$dest") != "$entry" ]]; then echo "Existing launcher differs; left untouched"; exit 1; fi
printf '%s\n' "$entry" >"$dest"
chmod +x "$dest"
gio set "$dest" metadata::trusted true || true
echo "$dest"
