"""
SightWatch - Multi-Camera RTSP Grid Viewer with Fall Guard AI.
"""
import os
import sys
import signal
import argparse

def fast_exit(signum=None, frame=None):
    try:
        from viewer.camera_manager import fleet
        fleet.shutdown()
    except Exception:
        pass
    os._exit(0)

try:
    signal.signal(signal.SIGINT, fast_exit)
    signal.signal(signal.SIGTERM, fast_exit)
except Exception:
    pass

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SightWatch Surveillance & Fall Guard System")
    parser.add_argument("--desktop", action="store_true", help="Launch OpenCV desktop window instead of web server")
    parser.add_argument("--port", type=int, default=8000, help="Web server port (default: 8000)")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Web server host (default: 0.0.0.0)")
    parser.add_argument("-n", "--grid", type=int, default=2, help="Grid size N for N x N desktop viewer")
    parser.add_argument("--width", type=int, default=640, help="Cell width for desktop viewer")
    args = parser.parse_args()

    if args.desktop:
        from viewer.desktop_grid import RTSPDesktopGrid
        cell_h = int(args.width * (9 / 16))
        viewer = RTSPDesktopGrid(grid_n=args.grid, cell_size=(args.width, cell_h))
        viewer.run()
    else:
        from viewer.app import run_server
        print(f"[*] Starting SightWatch Web Dashboard on http://localhost:{args.port}...")
        run_server(host=args.host, port=args.port)
