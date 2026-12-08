"""Serve the NeuroScape site as a plain static site (no model), for local viewing.

    python3 tools/serve.py            then open http://127.0.0.1:8000

Use this instead of `python3 -m http.server` for two reasons:
  * it always serves the project folder, whichever folder you start it from;
  * it tells the browser to check for newer files on every load. A plain http.server sends
    no caching rule, so a browser may keep using old JavaScript for hours after the files
    changed, and the page then runs a mix of old and new code.

Only the standard library is used. To also run the language model, start
pipeline/llm_server.py instead (not as well: one server per port).
"""
import argparse
import http.server
import pathlib
import socket

ROOT = pathlib.Path(__file__).resolve().parent.parent   # the project folder
DEFAULT_PORT = 8000
WAITING_CONNECTIONS = 128                               # how many new connections may wait to be answered
PORT_PROBE_SECONDS = 0.3                                # how long to wait when testing a port
LOCALHOST_ADDRESSES = ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1"))


class Handler(http.server.SimpleHTTPRequestHandler):
    """Answers every request with a file from the project folder."""

    def __init__(self, *args, **kwargs):
        """Serve files from ROOT, not from the folder the script was started in."""
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def end_headers(self):
        """Add the caching rule to every answer: always revalidate (unchanged files still answer 304)."""
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, fmt, *args):
        """Only report problems: print a request only if its status starts with 4 or 5."""
        # For a finished request the arguments are (request line, status, size).
        if len(args) > 1:
            status = str(args[1])
        else:
            status = ""
        if status.startswith(("4", "5")):
            super().log_message(fmt, *args)


class Server(http.server.ThreadingHTTPServer):
    """The server. It differs from the standard one only in how many connections may wait.

    When the page loads, the browser asks for about 60 files almost at once, each on a new
    connection. The standard server lets only 5 wait; the rest are refused, one file is then
    missing and the page stays on "Loading". A longer line fixes that.
    """

    request_queue_size = WAITING_CONNECTIONS


def port_in_use(port: int) -> bool:
    """Is any server already answering on this port, on either localhost address?"""
    for family, host in LOCALHOST_ADDRESSES:
        try:
            with socket.socket(family, socket.SOCK_STREAM) as probe:
                probe.settimeout(PORT_PROBE_SECONDS)
                # connect_ex returns 0 when something accepted the connection
                if probe.connect_ex((host, port)) == 0:
                    return True
        except OSError:
            pass
    return False


def main():
    """Read the port, refuse to start if it is taken, then serve until stopped."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()
    if port_in_use(args.port):
        raise SystemExit(f"Port {args.port} is already in use (another server is running). Stop it first, or pass --port.")
    with Server(("127.0.0.1", args.port), Handler) as server:
        print(f"NeuroScape (recorded examples only): http://127.0.0.1:{args.port}")
        server.serve_forever()


if __name__ == "__main__":
    main()
