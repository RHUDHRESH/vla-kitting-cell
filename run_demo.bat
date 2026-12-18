@echo off
REM Opens the 3D ball/crate demo. Type commands in this window. Extra args pass through (e.g. --speak, --seed 3, --no-llm)
wsl -d Ubuntu-24.04 -u root -- bash -lc "cd /mnt/c/Users/SEC/Desktop/vla && /root/vla-venv/bin/python scripts/demo.py %*"
