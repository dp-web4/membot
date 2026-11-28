#!/bin/bash
# Bind Sprout's system membot (:8000, the seat's snarc cartridge) to loopback.
# Run as dp: sudo is used for the /etc step and the restart.
# Exits non-zero unless the listener is 127.0.0.1:8000 only, loopback answers, and the LAN address does not.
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
fail=0
echo
echo "Listener (want 127.0.0.1:8000 only):"
ss -ltnH | grep ':8000 ' || echo "  NOT LISTENING - check: journalctl -u membot-sprout -n 30"
if ! ss -ltnH | grep -q '127\.0\.0\.1:8000 '; then
  echo "  FAIL: no 127.0.0.1:8000 listener"; fail=1
fi
if ss -ltnH | grep ':8000 ' | grep -vq '127\.0\.0\.1:8000 '; then
  echo "  FAIL: a non-loopback :8000 listener is present"; fail=1
fi
echo
LAN=$(hostname -I | awk '{print $1}')
if [ -z "$LAN" ]; then
  echo "  FAIL: hostname -I gave no LAN address; the LAN check cannot run"; fail=1
else
  echo "From the LAN address $LAN (want: 000, i.e. refused):"
  code=$(curl -s -m3 -o /dev/null -w '%{http_code}' "http://$LAN:8000/" || true)
  echo "  $code"
  [ "$code" = "000" ] || { echo "  FAIL: LAN address answered"; fail=1; }
fi
echo "From loopback (want: an HTTP code, e.g. 404):"
code=$(curl -s -m3 -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/ || true)
echo "  $code"
[ "$code" != "000" ] || { echo "  FAIL: loopback did not answer"; fail=1; }
echo
if [ "$fail" -ne 0 ]; then echo "RESULT: FAIL"; exit 1; fi
echo "RESULT: OK"
