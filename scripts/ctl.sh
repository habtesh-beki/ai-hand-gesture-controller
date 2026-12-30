#!/usr/bin/env bash
# Control a running app from anywhere: ctl.sh pause | stop
# Bind these to GNOME custom shortcuts, because ESC/SPACE only work while the
# app window has keyboard focus.
PID_FILE="${XDG_RUNTIME_DIR:-/tmp}/hand-gesture-controller.pid"
[ -f "$PID_FILE" ] || { echo "not running"; exit 1; }
case "${1:-}" in
  pause) kill -USR1 "$(cat "$PID_FILE")" ;;
  stop)  kill -TERM "$(cat "$PID_FILE")" ;;
  *) echo "usage: $0 pause|stop"; exit 2 ;;
esac
