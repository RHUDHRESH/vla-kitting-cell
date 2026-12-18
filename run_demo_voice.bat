@echo off
REM Same demo, but you talk to it and it talks back (typing still works). Needs a microphone.
wsl -d Ubuntu-24.04 -u root -- bash -lc "cd /mnt/c/Users/SEC/Desktop/vla && /root/vla-venv/bin/python scripts/demo.py --mic --speak %*"
