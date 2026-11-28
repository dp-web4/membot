#!/bin/bash
# Bind Sprout's system membot (:8000, the seat's snarc cartridge) to loopback.
# Run as dp: sudo is used for the /etc step and the restart.
# Undo: sudo rm /etc/systemd/system/membot-sprout.service.d/loopback.conf && sudo systemctl daemon-reload && sudo systemctl restart membot-sprout
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
sudo install -D -m 0644 "$HERE/loopback.conf" /etc/systemd/system/membot-sprout.service.d/loopback.conf
sudo systemctl daemon-reload
sudo systemctl restart membot-sprout
echo "waiting for membot to listen..."
for i in $(seq 1 30); do
  ss -ltnH | grep -q ':8000 ' && break
  sleep 2
done
echo
echo "Listener (want 127.0.0.1:8000, not 0.0.0.0:8000):"
ss -ltnH | grep ':8000 ' || echo "  NOT LISTENING - check: journalctl -u membot-sprout -n 30"
echo
echo "From the LAN address (want: refused/000):"
curl -s -m3 -o /dev/null -w '  %{http_code}\n' http://10.0.0.37:8000/ || true
echo "From loopback (want: an HTTP code, e.g. 404):"
curl -s -m3 -o /dev/null -w '  %{http_code}\n' http://127.0.0.1:8000/ || true
