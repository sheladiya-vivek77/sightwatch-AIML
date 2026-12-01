import os
import time
import argparse
from typing import List, Tuple, Optional
import cv2
import numpy as np
from dotenv import load_dotenv

from .camera_manager import CameraStream, CameraFleetManager, fleet

load_dotenv()


class RTSPDesktopGrid:
    """
    Lightweight desktop OpenCV grid viewer reusing the core CameraFleetManager.
    """
    def __init__(
        self,
        grid_n: int = 2,
        cell_size: Tuple[int, int] = (640, 360),
        window_title: str = "SightWatch Desktop Grid",
    ):
        self.grid_n = grid_n
        self.total_slots = grid_n * grid_n
        self.cell_w, self.cell_h = cell_size
        self.window_title = window_title

    def build_grid_frame(self) -> np.ndarray:
        cameras = list(fleet.cameras.values())
        rows = []

        for r in range(self.grid_n):
            cols = []
            for c in range(self.grid_n):
                idx = r * self.grid_n + c
                if idx < len(cameras):
                    cam = cameras[idx]
                    raw_frame = cam.get_latest_raw()

                    if raw_frame is not None:
                        cell = np.zeros((self.cell_h, self.cell_w, 3), dtype=np.uint8)
                        h, w = raw_frame.shape[:2]
                        x_off = max(0, (self.cell_w - w) // 2)
                        y_off = max(0, (self.cell_h - h) // 2)
                        p_w = min(w, self.cell_w)
                        p_h = min(h, self.cell_h)
                        cell[y_off : y_off + p_h, x_off : x_off + p_w] = raw_frame[:p_h, :p_w]

                        color = (0, 255, 0) if cam.is_connected else (0, 0, 255)
                        cv2.circle(cell, (15, 15), 5, color, -1)
                        fg_tag = " [AI ON]" if cam.fall_guard.enabled else ""
                        info = f"{cam.name}{fg_tag} | {cam.fps:.1f} FPS"
                        cv2.putText(cell, info, (28, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                    else:
                        cell = np.zeros((self.cell_h, self.cell_w, 3), dtype=np.uint8)
                        cv2.putText(cell, f"{cam.name} (Connecting...)", (20, self.cell_h // 2),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1, cv2.LINE_AA)
                else:
                    cell = np.zeros((self.cell_h, self.cell_w, 3), dtype=np.uint8)
                    cv2.rectangle(cell, (0, 0), (self.cell_w - 1, self.cell_h - 1), (30, 30, 30), 1)
                    cv2.putText(cell, f"Slot {idx+1} (Empty)", (20, self.cell_h // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1, cv2.LINE_AA)

                cols.append(cell)
            rows.append(np.hstack(cols))

        return np.vstack(rows)

    def run(self):
        cv2.namedWindow(self.window_title, cv2.WINDOW_NORMAL)
        print(f"[*] Started desktop viewer ({self.grid_n}x{self.grid_n}). Press 'q' to exit.")

        prev_time = time.time()
        fps = 0.0

        try:
            while True:
                grid = self.build_grid_frame()
                now = time.time()
                dt = now - prev_time
                prev_time = now
                if dt > 0:
                    fps = 0.9 * fps + 0.1 * (1.0 / dt)

                cv2.imshow(f"{self.window_title} ({fps:.1f} UI FPS)", grid)
                if cv2.waitKey(15) & 0xFF in (27, ord('q'), ord('Q')):
                    break
        finally:
            cv2.destroyAllWindows()


def run_desktop():
    parser = argparse.ArgumentParser(description="SightWatch Desktop RTSP Grid")
    parser.add_argument("-n", "--grid", type=int, default=2, help="N for N x N grid")
    parser.add_argument("--width", type=int, default=640, help="Target cell width")
    args = parser.parse_args()

    cell_h = int(args.width * (9 / 16))
    desktop_app = RTSPDesktopGrid(grid_n=args.grid, cell_size=(args.width, cell_h))
    desktop_app.run()


if __name__ == "__main__":
    run_desktop()
