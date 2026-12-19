#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
dest=$(xdg-user-dir DESKTOP)/Glimmer-B70.desktop
entry=$(cat <<EOF
[Desktop Entry]
Type=Application
Name=Glimmer B70 (DFlash-2)
Comment=Start local Muse Glimmer 1.5 30B (LoRA + DFlash-2) in a visible terminal on port 8099
Exec=/usr/bin/konsole --hold -p tabtitle="Glimmer B70" -e "$PWD/start.sh" D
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
