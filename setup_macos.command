#!/bin/zsh
set -e
cd -- "${0:A:h}"
for candidate in /opt/homebrew/bin/python3.13 /opt/homebrew/bin/python3.12 python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys; sys.exit(not ((3,10) <= sys.version_info[:2] <= (3,13)))' 2>/dev/null; then
    "$candidate" scripts/setup.py "$@"
    read 'setup_reply?Press Return to close.'
    exit 0
  fi
done
print 'Install 64-bit Python 3.10 through 3.13 from python.org and try again.'
read 'setup_reply?Press Return to close.'
exit 1
