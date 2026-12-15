import csv
import os
import socket
import struct
import time
import tkinter as tk
from tkinter import ttk
from collections import deque

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np

LISTEN_IP = "0.0.0.0"
LISTEN_PORT = 4210
ROBOT_IP = "192.168.4.1"
CMD_PORT = 4211

HEADER_STRUCT = struct.Struct("<2sBBB")
SAMPLE_STRUCT = struct.Struct("<I6fB3x")
WINDOW_SEC = 5.0


class TuningDashboard:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("SBR-ESP32 Tuning Dashboard")

        self.rx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.rx_sock.bind((LISTEN_IP, LISTEN_PORT))
        self.rx_sock.setblocking(False)

        self.tx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        self.t_buf = deque()
        self.th_deg_buf = deque()
        self.th_dot_buf = deque()
        self.u_buf = deque()

        self.recording = False
        self.csv_file = None
        self.csv_writer = None

        self._build_ui()
        self._poll_loop()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self):
        top = ttk.Frame(self.root, padding=8)
        top.pack(side=tk.TOP, fill=tk.X)

        self.target_var = tk.StringVar(value="127.0.0.1")
        ttk.Label(top, text="Robot IP:").pack(side=tk.LEFT)
        ttk.Entry(top, textvariable=self.target_var, width=14).pack(side=tk.LEFT, padx=(2, 10))
        ttk.Button(top, text="Use 192.168.4.1", command=lambda: self.target_var.set(ROBOT_IP)).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Use 127.0.0.1", command=lambda: self.target_var.set("127.0.0.1")).pack(side=tk.LEFT, padx=2)

        ttk.Button(top, text="Start (M,1)", command=lambda: self._send_cmd("M,1")).pack(side=tk.LEFT, padx=(16, 4))
        ttk.Button(top, text="Stop (M,0)", command=lambda: self._send_cmd("M,0")).pack(side=tk.LEFT, padx=4)

        self.rec_btn = ttk.Button(top, text="Record", command=self._toggle_record)
        self.rec_btn.pack(side=tk.LEFT, padx=8)

        self.status_var = tk.StringVar(value="Ready | Not Recording")
        ttk.Label(top, textvariable=self.status_var).pack(side=tk.RIGHT)

        sliders = ttk.Frame(self.root, padding=8)
        sliders.pack(side=tk.TOP, fill=tk.X)

        self.kp_var = tk.DoubleVar(value=20.0)
        self.kd_var = tk.DoubleVar(value=1.0)
        self.off_var = tk.DoubleVar(value=0.0)

        self._add_slider(sliders, "Kp", self.kp_var, 0.0, 100.0, 0)
        self._add_slider(sliders, "Kd", self.kd_var, 0.0, 10.0, 1)
        self._add_slider(sliders, "Offset (deg)", self.off_var, -5.0, 5.0, 2)

        ttk.Button(sliders, text="Send Gains", command=self._send_gains).grid(row=0, column=3, rowspan=3, padx=12)

        fig, (self.ax_th, self.ax_td, self.ax_u) = plt.subplots(3, 1, figsize=(8.5, 6.5), sharex=True)
        (self.line_th,) = self.ax_th.plot([], [], color="tab:blue")
        self.ax_th.set_ylabel("θ (deg)")
        self.ax_th.grid(True)

        (self.line_td,) = self.ax_td.plot([], [], color="tab:orange")
        self.ax_td.set_ylabel("θ̇ (rad/s)")
        self.ax_td.grid(True)

        (self.line_u,) = self.ax_u.plot([], [], color="tab:green")
        self.ax_u.set_ylabel("u")
        self.ax_u.set_xlabel("Time (s, last 5s)")
        self.ax_u.grid(True)

        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=self.root)
        canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.canvas = canvas

    def _add_slider(self, parent, label, var, lo, hi, row):
        ttk.Label(parent, text=label, width=12).grid(row=row, column=0, sticky=tk.W)
        scale = ttk.Scale(parent, from_=lo, to=hi, variable=var, orient=tk.HORIZONTAL, length=260)
        scale.grid(row=row, column=1, padx=6)
        val_lbl = ttk.Label(parent, text=f"{var.get():.2f}", width=7)
        val_lbl.grid(row=row, column=2)
        var.trace_add("write", lambda *_: val_lbl.config(text=f"{var.get():.2f}"))

    def _send_cmd(self, text: str):
        ip = self.target_var.get().strip() or ROBOT_IP
        self.tx_sock.sendto(text.encode("utf-8"), (ip, CMD_PORT))
        self.status_var.set(f"Sent '{text}' -> {ip}:{CMD_PORT}")

    def _send_gains(self):
        cmd = f"G,{self.kp_var.get():.3f},{self.kd_var.get():.3f},{self.off_var.get():.3f}"
        self._send_cmd(cmd)

    def _toggle_record(self):
        if not self.recording:
            os.makedirs("data/real_runs", exist_ok=True)
            fname = os.path.join("data", "real_runs", f"run_{int(time.time())}.csv")
            self.csv_file = open(fname, "w", newline="", encoding="utf-8")
            self.csv_writer = csv.writer(self.csv_file)
            self.csv_writer.writerow(["t_s", "t_us", "theta_rad", "theta_deg", "theta_dot", "phi", "phi_dot", "u", "v_supply", "mode"])
            self.recording = True
            self.rec_btn.config(text="Stop Record")
            self.status_var.set(f"Recording -> {fname}")
        else:
            self.recording = False
            if self.csv_file:
                self.csv_file.close()
                self.csv_file = None
                self.csv_writer = None
            self.rec_btn.config(text="Record")
            self.status_var.set("Stopped recording")

    def _poll_loop(self):
        latest_t = self.t_buf[-1] if self.t_buf else None

        while True:
            try:
                pkt, _ = self.rx_sock.recvfrom(4096)
            except BlockingIOError:
                break

            if len(pkt) < HEADER_STRUCT.size:
                continue
            magic, _ver, count, _seq = HEADER_STRUCT.unpack_from(pkt, 0)
            if magic != b"SB":
                continue

            offset = HEADER_STRUCT.size
            for _ in range(count):
                if offset + SAMPLE_STRUCT.size > len(pkt):
                    break
                t_us, th, th_dot, phi, phi_dot, u, v_sup, mode = SAMPLE_STRUCT.unpack_from(pkt, offset)
                offset += SAMPLE_STRUCT.size

                t_s = t_us * 1e-6
                th_deg = float(np.rad2deg(th))
                latest_t = t_s

                self.t_buf.append(t_s)
                self.th_deg_buf.append(th_deg)
                self.th_dot_buf.append(th_dot)
                self.u_buf.append(u)

                if self.recording and self.csv_writer:
                    self.csv_writer.writerow([f"{t_s:.6f}", t_us, th, th_deg, th_dot, phi, phi_dot, u, v_sup, mode])

        if latest_t is not None:
            cutoff = latest_t - WINDOW_SEC
            while self.t_buf and self.t_buf[0] < cutoff:
                self.t_buf.popleft()
                self.th_deg_buf.popleft()
                self.th_dot_buf.popleft()
                self.u_buf.popleft()

            t_arr = np.array(self.t_buf)
            th_arr = np.array(self.th_deg_buf)
            td_arr = np.array(self.th_dot_buf)
            u_arr = np.array(self.u_buf)

            self.line_th.set_data(t_arr, th_arr)
            self.line_td.set_data(t_arr, td_arr)
            self.line_u.set_data(t_arr, u_arr)

            for ax, arr in [(self.ax_th, th_arr), (self.ax_td, td_arr), (self.ax_u, u_arr)]:
                ax.set_xlim(max(0.0, latest_t - WINDOW_SEC), max(WINDOW_SEC, latest_t))
                if len(arr) > 0:
                    lo, hi = float(np.min(arr)), float(np.max(arr))
                    pad = max(1e-3, 0.1 * (hi - lo))
                    ax.set_ylim(lo - pad, hi + pad)

            self.canvas.draw_idle()

        self.root.after(30, self._poll_loop)

    def _on_close(self):
        if self.csv_file:
            self.csv_file.close()
        self.rx_sock.close()
        self.tx_sock.close()
        self.root.destroy()


def main():
    root = tk.Tk()
    TuningDashboard(root)
    root.mainloop()


if __name__ == "__main__":
    main()