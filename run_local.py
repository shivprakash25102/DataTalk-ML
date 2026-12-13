"""Start the local app on a free loopback port and open it on macOS."""

from pathlib import Path
import socket
import subprocess
import sys
import time


def local_port():
    for port in range(8531, 8551):
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                pass
    sys.exit(
        "All demo ports are busy. Stop an earlier DataTalk terminal with Control+C."
    )


def main():
    port = local_port()
    target = Path(__file__).resolve().with_name("app.py")
    python = sys.executable
    print(f"DataTalk ML is starting at http://127.0.0.1:{port}", flush=True)
    cmd = [
        str(python),
        "-m",
        "streamlit",
        "run",
        str(target),
        "--server.address=127.0.0.1",
        "--server.port=" + str(port),
        "--browser.serverAddress=127.0.0.1",
        "--server.headless=true",
        "--browser.gatherUsageStats=false",
    ]
    child = subprocess.Popen(cmd)
    try:
        if sys.platform == "darwin":
            for _ in range(120):
                if child.poll() is not None:
                    break
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.15):
                        pass
                except OSError:
                    time.sleep(0.15)
                    continue
                subprocess.run(
                    ["/usr/bin/open", "http://127.0.0.1:" + str(port)], check=False
                )
                break
        return child.wait()
    except KeyboardInterrupt:
        if child.poll() is None:
            child.terminate()
            child.wait()
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
