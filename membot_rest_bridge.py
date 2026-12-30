"""
Thin REST bridge for membot — exposes store/search/mount as plain HTTP POST.
Written for SNARC's membot-bridge.ts experiment; SNARC moved to membot_server.py's
:8000 /api/* on 2026-03-26 (snarc 6cb40ca), so this bridge has no known caller.
Runs alongside the MCP server.

Usage:
    .venv/bin/python membot_rest_bridge.py --port 8001             # read-only
    .venv/bin/python membot_rest_bridge.py --port 8001 --writable  # /store, /save

Endpoints:
    POST /store   {"content": "...", "tags": "..."}  → {"ok": true, "msg": "..."}
    POST /search  {"query": "...", "top_k": 5}       → {"results": [...]}
    POST /mount   {"name": "..."}                     → {"ok": true, "msg": "..."}
    POST /save    {}                                  → {"ok": true, "msg": "..."}
    GET  /status                                      → {"mounted": "...", "count": N}
"""

import argparse
import json
import sys
import os

# Add membot to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from http.server import HTTPServer, BaseHTTPRequestHandler
import membot_server as mb
import readonly_gate


def _tool(name):
    """The plain Python function behind an @mcp.tool(), callable directly.

    WITHOUT THIS THE WHOLE BRIDGE IS DEAD. Measured 2026-12-05 against the
    installed fastmcp 2.14.5: @mcp.tool() returns a FunctionTool object and
    callable(membot_server.memory_search) is False. Every endpoint here called
    mb.<tool>(...) directly, so every request raised
    "TypeError: 'FunctionTool' object is not callable" before reaching any
    logic. This is pre-existing and version-driven -- an older fastmcp returned
    the bare function, so the code was correct when written and stopped being
    correct without anyone touching it.

    Resolving through .fn with a fallback keeps it working under both, so the
    bridge does not break again on the next fastmcp bump in either direction.
    """
    obj = getattr(mb, name)
    fn = getattr(obj, "fn", None)
    if fn is not None and callable(fn):
        return fn
    if callable(obj):
        return obj
    raise RuntimeError(
        f"membot_server.{name} is a {type(obj).__name__} with no callable .fn; "
        "the MCP decorator's return type changed again")


def _parse_search_meta(text):
    """Pull the MEMBOT-META line off a search reply. Returns a dict, or None.

    The meta line is always FIRST, so this reads one line and stops rather than
    scanning a reply that may carry hundreds of lines of passages.

    Returns None rather than {} when there is no meta line, and the caller must
    treat that as NOT ok. A reply without one came from a path that was never
    wired, or from an older server -- either way the caller cannot tell "looked
    and found nothing" from "never looked", which is the exact condition this
    protocol exists to remove. Silence is not success.
    """
    if not text:
        return None
    prefix = getattr(mb, 'SEARCH_META_PREFIX', 'MEMBOT-META ')
    first = text.split("\n", 1)[0]
    if not first.startswith(prefix):
        return None
    try:
        parsed = json.loads(first[len(prefix):])
    except (ValueError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None

import service_identity

# Auto-mount default cartridge on startup
_default_session = "snarc-bridge"

# ⛔ READ-ONLY UNTIL STARTUP SAYS OTHERWISE (2026-12-30, dp-web4/membot fork).
# This bridge calls tool functions in-process, so readonly_gate's FastMCP middleware
# never sees its calls, and _server_config["read_only"] stayed at its False default
# because main() never ran. /store and /save wrote whatever flags were set.
# ⇒ The bridge now asks the SAME gate itself, before every tool call, and it is
#   read-only unless started with --writable, which is the server's posture too.
#   It also sets _server_config so each tool's own _write_blocked is a second line.
_read_only = True

# endpoint -> the tool it calls. The gate is asked about the tool, not the URL.
_ENDPOINT_TOOL = {
    '/store': 'memory_store', '/search': 'memory_search',
    '/mount': 'mount_cartridge', '/save': 'save_cartridge',
}  # GET /status is served by do_GET and is not a POST endpoint


def _gate(tool):
    """Why `tool` may not run through this bridge now, or None if it may.

    public_keyless is False because a non-loopback bind is refused at startup, so
    every caller that reaches us is on this machine.
    """
    return readonly_gate.refusal(tool, read_only=_read_only, public_keyless=False)


def _host_is_loopback(host_header):
    """The request's Host header names this machine. Closes DNS rebinding: a page on
    attacker.example that re-points its name at 127.0.0.1 still sends that name."""
    h = (host_header or '').strip().lower()
    if h.startswith('['):
        h = h[1:].split(']', 1)[0]
    elif h.count(':') == 1:
        h = h.split(':', 1)[0]
    return bool(h) and mb._bind_is_loopback(h)


def _browser_refusal(headers):
    """(code, reason) if this POST could be a foreign web page writing, else None.

    Mirrors the MCP server's _refuse_browser_write: a page can send a text/plain
    "simple request" with no preflight, and the bridge used to json.loads any body.
    Requiring application/json forces a preflight, which this bridge never answers.
    """
    if not _host_is_loopback(headers.get('Host')):
        return 403, 'Host header is not loopback'
    if headers.get('Origin'):
        return 403, 'browser Origin refused; this bridge serves local programs only'
    ctype = (headers.get('Content-Type') or '').split(';', 1)[0].strip().lower()
    if ctype != 'application/json':
        return 415, 'Content-Type must be application/json'
    return None

# What this process actually bound to, filled in at startup. Reported by /status so
# exposure is read off the running process rather than inferred from a unit file --
# the committed unit is not the running unit.
_bound_host = None
_bound_port = None


class BridgeHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        bad = _browser_refusal(self.headers)
        if bad:
            self._json({'ok': False, 'refused': bad[1]}, bad[0])
            return
        tool = _ENDPOINT_TOOL.get(self.path)
        if tool is None:
            self._json({'error': 'unknown endpoint'}, 404)
            return
        why = _gate(tool)
        if why:
            self._json({'ok': False, 'refused': why}, 403)
            return
        try:
            # max(0, ...): rfile.read(-1) reads to EOF and stalls this single-threaded server
            length = max(0, int(self.headers.get('Content-Length', 0)))
            body = json.loads(self.rfile.read(length)) if length else {}
        except (ValueError, TypeError):
            self._json({'ok': False, 'error': 'body is not JSON'}, 400)
            return
        if not isinstance(body, dict):
            self._json({'ok': False, 'error': 'body must be a JSON object'}, 400)
            return

        if self.path == '/store':
            result = _tool('memory_store')(
                content=body.get('content', ''),
                tags=body.get('tags', ''),
                session_id=_default_session,
            )
            self._json({'ok': 'Stored' in result, 'msg': result})

        elif self.path == '/search':
            result = _tool('memory_search')(
                query=body.get('query', ''),
                top_k=body.get('top_k', 5),
                verbose=body.get('verbose', False),
                session_id=_default_session,
            )
            # WAS {'ok': True} UNCONDITIONALLY, found 2026-12-05. Search could
            # not report failure over REST at all -- the same fail-open that
            # /save and /mount were fixed for. A thrown search, an unmounted
            # session and an empty result all arrived identical.
            # SNIFF FOR SUCCESS, DEFAULT EVERYTHING ELSE TO FAILURE. no_match
            # and no_visible_match ARE ok: the search ran and the honest answer
            # was nothing. That is the distinction this whole change is for.
            #
            # stale_mount is NOT ok, and the line between it and no_match is
            # the one worth stating: no_match is a CORRECT empty answer, while
            # stale_mount is a POSSIBLY-WRONG one, because the view is behind
            # the file on disk. A caller told `ok` would act on the result
            # instead of remounting -- which is the same fail-open this
            # endpoint was fixed for earlier today.
            meta = _parse_search_meta(result)
            status = meta.get('status') if meta else None
            self._json({'ok': status in ('ok', 'no_match', 'no_visible_match'),
                        'status': status,
                        'meta': meta,
                        'raw': result})

        elif self.path == '/mount':
            result = _tool('mount_cartridge')(
                name=body.get('name', ''),
                session_id=_default_session,
            )
            self._json({'ok': 'Mounted' in result, 'msg': result})

        elif self.path == '/save':
            result = _tool('save_cartridge')(session_id=_default_session)
            self._json({'ok': 'Saved' in result, 'msg': result})

        else:
            self._json({'error': 'unknown endpoint'}, 404)

    def do_GET(self):
        if not _host_is_loopback(self.headers.get('Host')):
            self._json({'ok': False, 'refused': 'Host header is not loopback'}, 403)
            return
        if self.path == '/status':
            result = _tool('get_status')(session_id=_default_session)
            # ⭐ WHICH PROGRAM AND WHICH BUILD, and here it matters more than on the
            # MCP server. This bridge is a SECOND server in the same directory with
            # none of that one's protections: no authentication, unconditionally
            # writable, one shared session id for every caller. On 2026-11-14 it was
            # found on two fleet seats bound to all interfaces because the loopback
            # default had been applied to membot_server.py and nobody looked here.
            # ⇒ role="rest-bridge" is how a caller or a sweep tells the two apart
            #   from the outside, which is exactly what nobody could do that day.
            self._json({
                'ok': True,
                'service': service_identity.service_block(
                    'rest-bridge',
                    host=_bound_host, port=_bound_port,
                    # Stated rather than left to be assumed. Every one of these is a
                    # fact an operator has been surprised by.
                    authentication=None,
                    writable=not _read_only,
                    shared_session=_default_session,
                ),
                'raw': result,
            })
        else:
            self._json({'error': 'unknown endpoint'}, 404)

    def _json(self, data, code=200):
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def log_message(self, format, *args):
        # Suppress default logging — membot already logs
        pass


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8001)
    parser.add_argument(
        '--host', default='127.0.0.1',
        help="Bind address. Default 127.0.0.1, loopback only. Pass 0.0.0.0 to accept "
             "connections from other machines. Must be loopback: this bridge has "
             "no authentication, so a non-loopback bind is REFUSED (exit 2). Put "
             "an authenticating proxy in front if it must be reachable.")
    parser.add_argument(
        '--writable', action='store_true',
        help="Allow /store and /save. Without it the bridge is read-only, decided by "
             "readonly_gate.py, the same gate as the MCP server.")
    args = parser.parse_args()

    # Was hard-coded to 0.0.0.0, with no flag. Found 2026-11-14 by cbp-claude during
    # the fleet listener check, on two seats.
    #
    # The fix that created the gap: 9d7c471 (2026-10-18) made 127.0.0.1 the default
    # for membot_server.py and nobody looked at the second server in the same
    # directory. test_bind_and_auth_defaults.py checks that 'default="0.0.0.0"' does
    # not appear in membot_server.py's source, which a hard-coded HTTPServer tuple in
    # another file passes trivially. A check matching one pattern in one file, read as
    # covering the behaviour.
    #
    # Why this is worse here than on the server, and why the posture differs:
    #   - No auth exists. MEMBOT_API_KEY cannot help: the middleware that enforces it
    #     is a FastMCP protocol hook, and this bridge calls the tool functions
    #     in-process, so the key is never consulted.
    #   - Always writable. _server_config defaults to read_only=False and this entry
    #     point never runs the main() that would set it from --writable. /store and
    #     /save therefore work regardless of any flag.
    #   - No caller identity. _default_session is a constant, so every caller shares
    #     one session.
    # => On the server, exposure can be made safe by requiring a key. Here there is
    #    nothing to require, so exposure has to be refused instead. Staged: warn now,
    #    refuse from 2026-11-18, so fleet units can add --host first.
    #
    # 2026-12-30 (fork): the promised 11-18 refusal never landed upstream (at 9529e10
    # it still only warned). It lands here, and --writable replaces "always writable".
    bind_loopback = mb._bind_is_loopback(args.host)
    if not bind_loopback:
        print(f"REFUSED: --host {args.host} is not loopback. This bridge has no "
              "authentication. Bind 127.0.0.1 and put an authenticating proxy in "
              "front if it must be reachable.", file=sys.stderr)
        sys.exit(2)
    _read_only = not args.writable
    mb._server_config["read_only"] = _read_only
    _bound_host, _bound_port = args.host, args.port

    print(f"Membot REST bridge on {args.host}:{args.port}")
    # Identity on the boot line, same as the MCP server. ASCII only -- cp1252 console.
    print("Service: " + service_identity.describe(
        "rest-bridge", host=args.host, port=args.port))
    print("Bound to loopback - not reachable from other machines.")
    print("Writable: " + ("yes (--writable)" if not _read_only
                          else "no - /store and /save refused; pass --writable"))

    HTTPServer((args.host, args.port), BridgeHandler).serve_forever()
