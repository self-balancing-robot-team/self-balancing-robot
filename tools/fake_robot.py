import socket
import struct
import time
import numpy as np

TX_IP = "127.0.0.1"
TX_PORT = 4210
RX_PORT = 4211

SAMPLE_STRUCT = struct.Struct("<I6fB3x")  # t_us, theta, theta_dot, phi, phi_dot, u, V_supply, mode, 3 pad = 32 bytes
HEADER_STRUCT = struct.Struct("<2sBBB")  # 'SB', version, count, seq = 6 bytes


def main():
    tx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    rx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx_sock.bind(("0.0.0.0", RX_PORT))
    rx_sock.setblocking(False)

    seq = 0
    t0 = time.perf_counter()
    batch_samples = 10
    dt = 0.005

    print(f"Fake robot streaming to {TX_IP}:{TX_PORT}, listening on :{RX_PORT}...")
    try:
        while True:
            # Check incoming commands from dashboard
            while True:
                try:
                    data, addr = rx_sock.recvfrom(1024)
                    msg = data.decode("utf-8", errors="replace").strip()
                    print(f"[CMD from {addr}] {msg}")
                except BlockingIOError:
                    break

            now = time.perf_counter()
            pkt = bytearray(HEADER_STRUCT.pack(b"SB", 1, batch_samples, seq & 0xFF))
            seq = (seq + 1) & 0xFF

            for i in range(batch_samples):
                elapsed = (now - t0) + i * dt
                t_us = int(elapsed * 1_000_000) & 0xFFFFFFFF
                theta = float(np.deg2rad(3.0 * np.sin(2.0 * np.pi * 1.2 * elapsed)))
                theta_dot = float(np.deg2rad(3.0 * 2.0 * np.pi * 1.2 * np.cos(2.0 * np.pi * 1.2 * elapsed)))
                u = float(0.4 * np.sin(2.0 * np.pi * 1.2 * elapsed))
                pkt.extend(SAMPLE_STRUCT.pack(t_us, theta, theta_dot, 0.0, 0.0, u, 12.0, 1))

            tx_sock.sendto(bytes(pkt), (TX_IP, TX_PORT))
            time.sleep(batch_samples * dt)
    except KeyboardInterrupt:
        print("\nStopped fake robot.")
    finally:
        tx_sock.close()
        rx_sock.close()


if __name__ == "__main__":
    main()