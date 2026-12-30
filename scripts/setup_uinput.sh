#!/usr/bin/env bash
# OPTIONAL, needs sudo. Lets the locally logged-in user create virtual input devices.
# Note: any program you run can then inject input. Undo with: --remove
set -euo pipefail
RULE=/etc/udev/rules.d/70-hand-gesture-uinput.rules
if [ "${1:-}" = "--remove" ]; then
  sudo rm -f "$RULE"
  sudo udevadm control --reload
  sudo setfacl -b /dev/uinput
  echo "removed"; exit 0
fi
echo 'KERNEL=="uinput", SUBSYSTEM=="misc", TAG+="uaccess", OPTIONS+="static_node=uinput"' | sudo tee "$RULE" >/dev/null
sudo modprobe uinput
sudo udevadm control --reload
sudo udevadm trigger --sysname-match=uinput
sleep 1
[ -w /dev/uinput ] && echo "OK: /dev/uinput is writable" || echo "Log out and back in, then check again."
