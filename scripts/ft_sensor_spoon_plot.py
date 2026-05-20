import time
import socket
import struct
from collections import deque
import numpy as np
import threading
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import csv
import datetime
import os

# Class for the external force-torque sensor

def get_incremented_recording_path(directory, base_name, ext="csv"):
    if not os.path.exists(directory):
        os.makedirs(directory)
    path = os.path.join(directory, f"{base_name}_0.{ext}")
    counter = 1
    while os.path.exists(path):
        path = os.path.join(directory, f"{base_name}_{counter}.{ext}")
        counter += 1
    return path


class FTSessionRecorder:
    def __init__(self, save_directory, file_prefix="ft_sensor_data"):
        self._save_directory = save_directory
        self._file_prefix = file_prefix
        self._recording = False
        self._lock = threading.Lock()
        self._rows = []
        self._recording_start_time = None

    def start(self, start_time=None):
        with self._lock:
            self._rows = []
            self._recording = True
            self._recording_start_time = time.time() if start_time is None else float(start_time)
        print("[Recorder] Recording started.")

    def stop_and_save(self, save_path=None):
        with self._lock:
            self._recording = False
            rows = list(self._rows)
            start_time = self._recording_start_time

        if save_path is None:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = get_incremented_recording_path(
                self._save_directory,
                f"{self._file_prefix}_{timestamp}",
                ext="csv",
            )
        else:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)

        with open(save_path, mode="w", newline="") as csvfile:
            fieldnames = ["timestamp", "elapsed_s", "fx", "fy", "fz", "mx", "my", "mz"]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        duration = 0.0
        if start_time is not None:
            duration = time.time() - start_time
        print(f"[Recorder] Recording stopped. Saved {len(rows)} samples to: {save_path}")
        print(f"[Recorder] Duration: {duration:.3f}s")
        return save_path

    def add_sample(self, fx, fy, fz, mx, my, mz):
        with self._lock:
            if not self._recording:
                return

            now = datetime.datetime.now()
            elapsed_s = 0.0
            if self._recording_start_time is not None:
                elapsed_s = time.time() - self._recording_start_time

            self._rows.append(
                {
                    "timestamp": now.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                    "elapsed_s": f"{elapsed_s:.6f}",
                    "fx": fx,
                    "fy": fy,
                    "fz": fz,
                    "mx": mx,
                    "my": my,
                    "mz": mz,
                }
            )

# CircularBuffer Class
class CircularBuffer:
    def __init__(self, capacity=1024):
        self.buffer = deque(maxlen=capacity)

    def write(self, data):
        self.buffer.extend(data)

    def read(self, length):
        if length > len(self.buffer):
            raise ValueError("Not enough data in buffer.")
        return bytearray([self.buffer.popleft() for _ in range(length)])

    def clear(self, length):
        for _ in range(min(length, len(self.buffer))):
            self.buffer.popleft()

    def available(self):
        return len(self.buffer)


# M8218Parser Class
class M8218Parser:
    def __init__(self):
        self.circular_buffer = CircularBuffer()
        self.callback_function = None

    def set_callback(self, callback):
        self.callback_function = callback

    def parse_data_from_buffer(self):
        """
        Parse a data frame from the circular buffer.
        :return: A tuple containing delLen (data to delete) and parsed values (fx, fy, fz, mx, my, mz).
        """
        del_len = 0
        buffer_length = self.circular_buffer.available()
        if buffer_length < 31:  # Minimum frame size with checksum mode
            return del_len, None, None, None, None, None, None

        # Get the raw buffer data
        data = self.circular_buffer.read(buffer_length)

        # Find the header index
        head_index = self.parse_get_head_index(data)
        if head_index == -1:
            del_len = buffer_length - 1  # Discard all but the last byte
            return del_len, None, None, None, None, None, None

        # Validate the frame length
        if head_index + 31 > buffer_length:  # Ensure enough data for the full frame
            del_len = head_index  # Remove invalid data up to the header
            return del_len, None, None, None, None, None, None

        # Check the payload length
        frame_start = head_index + 2
        frame_len = data[frame_start] * 256 + data[frame_start + 1]
        if frame_len != 27:  # Frame length must be 27 bytes
            del_len = frame_start  # Skip the invalid frame
            return del_len, None, None, None, None, None, None

        # Extract floating-point values (fx, fy, fz, mx, my, mz)
        index = frame_start + 4
        try:
            fx, fy, fz, mx, my, mz = struct.unpack("ffffff", data[index:index + 24])
        except struct.error:
            del_len = index
            return del_len, None, None, None, None, None, None

        # Extract the checksum
        index += 24
        received_checksum = data[index]
        del_len = index + 1  # Mark this frame as processed

        # Calculate checksum
        calculated_checksum = 0x00
        for i in range(head_index + 6, head_index + 6 + 24):
            calculated_checksum = (calculated_checksum + data[i]) & 0xFF

        # Validate checksum
        if calculated_checksum != received_checksum:
            return del_len, None, None, None, None, None, None

        # Return parsed data
        return del_len, fx, fy, fz, mx, my, mz

    def parse_get_head_index(self, data):
        """
        Parse the buffer to find the header index.
        :param data: The raw buffer data.
        :return: The index of the frame header, or -1 if not found.
        """
        for i in range(len(data) - 1):
            # Assuming the header is identified by specific byte patterns (replace `HEADER_BYTE_1` and `HEADER_BYTE_2`)
            if data[i] == 0xAA and data[i + 1] == 0x55:  # Replace with actual header bytes
                return i
        return -1

    def on_received_data(self, data):
        """
        Handle incoming raw data and parse it.
        :param data: Raw binary data.
        """
        if not data:
            return False

        # Write data to the circular buffer
        self.circular_buffer.write(data)

        while self.circular_buffer.available() >= 31:  # Minimum frame size
            del_len, fx, fy, fz, mx, my, mz = self.parse_data_from_buffer()
            if del_len > 0:
                self.circular_buffer.clear(del_len)
                if fx is not None and self.callback_function:
                    self.callback_function(fx, fy, fz, mx, my, mz)
                    return fx, fy, fz, mx, my, mz
            else:
                break


# M8128TCPClient Class
class M8128TCPClient:
    def __init__(self, ip, port, sampling_rate, zero_offset=None):
        self.server_ip = ip
        self.server_port = port
        self.tcp_socket = None
        self.parser = M8218Parser()
        self._latest_data = None
        self.data_lock = threading.Lock()
        self._is_connected = False
        self._zero_offset = np.zeros(6)
        sampling_rate_str = str(sampling_rate)

        if zero_offset == True:
            # TODO find a more elegant way to implement this

            # Offset of spoon data collection tool w/o camera 
            # self._zero_offset = (-3524.64, 2090.21, -4843.67, 33.85, 17.03, -13.64)

            # Offset of spoon data collection tool w camera
            # self._zero_offset = (-1789.93, 3099.37, -4827.83, 34.00, 18.00, -0.80) #Estimation

            # Offset accurate calibration of 5 seconds when UMI is held in horizontal position
            # self._zero_offset = np.array([-1.79005154e+03, 3.09949991e+03, -4.82658793e+03, 3.40084661e+01, 1.80017378e+01, -7.76560581e-01])
            self._zero_offset = np.array([-3522.54950985, 2088.98823129, -4830.74448665, 33.84447459, 17.10146864, -13.64231047])

            # zero offset reference
            # self._zero_offset = np.zeros(6)
        else:
            self._zero_offset = np.zeros(6)

        # Set a callback to update the latest data
        self.parser.set_callback(self.update_latest_data)

        max_retries = 3
        self.open_tcp()
        if not self._is_connected:
            for attempt in range(1, max_retries+1):
                self.open_tcp()
                if self._is_connected:
                    break

                print(f"Attempt {attempt}/{max_retries}: Failed to connect to sensor...")
                if attempt < max_retries:
                    time.sleep(0.5)


        if not self.send_command("SMPF", sampling_rate_str):
                raise Exception("Error setting sampling rate.")

        if not self.send_command("DCKMD", "SUM"):  # Set checksum mode
            raise Exception("Error setting checksum mode.")

    def update_latest_data(self, fx, fy, fz, mx, my, mz):
        with self.data_lock:
            latest_data_arr = np.array([fx, fy, fz, mx, my, mz]) - self._zero_offset
            self._latest_data = tuple(latest_data_arr)
    
    def update_zero_offset(self, zero_offset=None):
        if zero_offset is None:
            zero_offset = self.get_curr_data()
        self._zero_offset = np.array(zero_offset)
    
    def get_latest_data_with_offset(self):
        """Gets the latest data with zero offset applied."""
        with self.data_lock:
            return self._latest_data

    def open_tcp(self):
        try:
            self.tcp_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            print(f"Connecting to {self.server_ip}:{self.server_port}...")
            self.tcp_socket.connect((self.server_ip, self.server_port))
            print("TCP connection established.")
            self._is_connected = True
        except Exception as e:
            print(f"Error opening TCP connection: {e}")
            self.tcp_socket = None

    def close_tcp(self):
        if self.tcp_socket:
            self.tcp_socket.close()
            print("TCP connection closed.")
    
    def send_command(self, command, params=""):
        """
        Send a command to the sensor and wait for acknowledgment.
        :param command: The command to send (e.g., "SMPF").
        :param params: Parameters for the command (e.g., "200").
        :return: True if acknowledgment is received, False otherwise.
        """
        if not self.tcp_socket:
            print("TCP connection is not established.")
            return False

        # Construct the AT command
        at_command = f"AT+{command}={params}\r\n"
        try:
            print(f"Sending command: {at_command.strip()}")
            self.tcp_socket.sendall(at_command.encode())

            if command == "GSD":
                print("Command sent, streaming will start.")
                return True

            # Wait for acknowledgment
            start_time = time.time()
            while True:
                if time.time() - start_time > 5:  # Timeout after 5 seconds
                    print("No response received (timeout).")
                    return False

                # Receive raw response
                response = self.tcp_socket.recv(1024)
                if response:
                    try:
                        decoded_response = response.decode().strip()  # Attempt to decode
                        print(f"Received response: {decoded_response}")
                        if decoded_response.startswith(f"ACK+{command}"):
                            self.parse_ack(decoded_response)
                            return True
                        else:
                            print("Unexpected response.")
                            return False
                    except UnicodeDecodeError:
                        # Handle raw binary data for non-decodable responses
                        print(f"Raw response received (binary): {response}")
                        return False
                    
        except Exception as e:
            print(f"Error sending command: {e}")
            return False
    
    def parse_ack(self, response):
        """
        Parse the acknowledgment response from the sensor.
        :param response: The response string (e.g., "ACK+SMPF=200").
        """
        if "=" in response:
            self.command_ack, self.params_ack = response[4:].split("=", 1)
        else:
            self.command_ack = response[4:]
            self.params_ack = ""
        self.is_ack_received = True
        print(f"Parsed ACK: {self.command_ack}, Params: {self.params_ack}")

    def stream_data(self):
        """
        Start streaming data and process it with the parser.
        """
        if not self.tcp_socket:
            print("TCP connection is not established.")
            return

        try:
            print("Streaming data from the sensor (Press Ctrl+C to stop)...")
            while True:
                data = self.tcp_socket.recv(1024)
                if data:
                    self.parser.on_received_data(data)
        except KeyboardInterrupt:
            print("\nStreaming stopped by user.")
        except Exception as e:
            print(f"Error while streaming data: {e}")
    
    def get_curr_data(self):
        """
        Get the latest data from the sensor.
        """
        if not self.tcp_socket:
            print("TCP connection is not established.")
            return None

        try:
            at_command = "AT+GOD\r\n"
            self.tcp_socket.sendall(at_command.encode())
            data = self.tcp_socket.recv(1024)
            # Parse the received data
            if data:
                fx, fy, fz, mx, my, mz = self.parser.on_received_data(data)
            return [fx, fy, fz, mx, my, mz]
        except Exception as e:
            print(f"Error getting current data: {e}")
            return None


class LiveFTPlotter:
    def __init__(self, max_points=1200, window_seconds=20.0):
        self.max_points = max_points
        self.window_seconds = window_seconds
        self.start_time = time.time()
        self.data_lock = threading.Lock()

        self.timestamps = deque(maxlen=max_points)
        self.fx = deque(maxlen=max_points)
        self.fy = deque(maxlen=max_points)
        self.fz = deque(maxlen=max_points)
        self.mx = deque(maxlen=max_points)
        self.my = deque(maxlen=max_points)
        self.mz = deque(maxlen=max_points)

        self.fig, self.axes = plt.subplots(6, 1, figsize=(11, 10), sharex=True)

        labels = ["Fx", "Fy", "Fz", "Mx", "My", "Mz"]
        y_units = ["Force", "Force", "Force", "Torque", "Torque", "Torque"]
        colors = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown"]

        self.lines = {}
        for ax, label, y_unit, color in zip(self.axes, labels, y_units, colors):
            line, = ax.plot([], [], label=label, color=color)
            ax.set_ylabel(y_unit)
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper left")
            self.lines[label] = line

        self.axes[-1].set_xlabel("Time (s)")

        self.fig.suptitle("Real-time Force/Torque Sensor Readings")
        self.fig.tight_layout()

    def add_sample(self, fx, fy, fz, mx, my, mz):
        t = time.time() - self.start_time
        with self.data_lock:
            self.timestamps.append(t)
            self.fx.append(fx)
            self.fy.append(fy)
            self.fz.append(fz)
            self.mx.append(mx)
            self.my.append(my)
            self.mz.append(mz)

    def _update_axis(self, ax, x, series):
        if len(x) == 0:
            return

        x_max = x[-1]
        x_min = max(0.0, x_max - self.window_seconds)
        ax.set_xlim(x_min, max(self.window_seconds, x_max))

        visible_vals = []
        for y in series:
            for xi, yi in zip(x, y):
                if xi >= x_min:
                    visible_vals.append(yi)

        if visible_vals:
            y_min = min(visible_vals)
            y_max = max(visible_vals)
            if abs(y_max - y_min) < 1e-9:
                pad = 0.5
            else:
                pad = 0.1 * (y_max - y_min)
            ax.set_ylim(y_min - pad, y_max + pad)

    def animate(self, _):
        with self.data_lock:
            x = list(self.timestamps)
            fx = list(self.fx)
            fy = list(self.fy)
            fz = list(self.fz)
            mx = list(self.mx)
            my = list(self.my)
            mz = list(self.mz)

        self.lines["Fx"].set_data(x, fx)
        self.lines["Fy"].set_data(x, fy)
        self.lines["Fz"].set_data(x, fz)
        self.lines["Mx"].set_data(x, mx)
        self.lines["My"].set_data(x, my)
        self.lines["Mz"].set_data(x, mz)

        self._update_axis(self.axes[0], x, [fx])
        self._update_axis(self.axes[1], x, [fy])
        self._update_axis(self.axes[2], x, [fz])
        self._update_axis(self.axes[3], x, [mx])
        self._update_axis(self.axes[4], x, [my])
        self._update_axis(self.axes[5], x, [mz])

        return tuple(self.lines.values())

    def start(self, interval_ms=100):
        self.anim = FuncAnimation(self.fig, self.animate, interval=interval_ms, blit=False, cache_frame_data=False)
        plt.show()
    

# Main Script
if __name__ == "__main__":
    SENSOR_IP = "192.168.1.108"  # Replace with your sensor's IP
    SENSOR_PORT = 4008           # Replace with your sensor's port

    client = M8128TCPClient(SENSOR_IP, SENSOR_PORT, sampling_rate=200, zero_offset=True)
    plotter = LiveFTPlotter(max_points=4000, window_seconds=20.0)

    default_save_dir = os.path.normpath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "recordings")
    )
    cycle_stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    cycle_dir = os.path.join(default_save_dir, f"session_{cycle_stamp}")
    os.makedirs(cycle_dir, exist_ok=True)
    ft_csv_path = os.path.join(cycle_dir, "ft_sensor_data.csv")
    recorder = FTSessionRecorder(save_directory=cycle_dir, file_prefix="ft_sensor_data")
    recorder.start()
    print(f"[Recorder] Saving CSV to: {ft_csv_path}")
    

    def on_sensor_data(fx, fy, fz, mx, my, mz):
        client.update_latest_data(fx, fy, fz, mx, my, mz)
        corrected = client.get_latest_data_with_offset()
        if corrected is None:
            return
        fx_c, fy_c, fz_c, mx_c, my_c, mz_c = corrected
        print(
            f"Force: ({fx_c:.2f}, {fy_c:.2f}, {fz_c:.2f}), "
            f"Torque: ({mx_c:.2f}, {my_c:.2f}, {mz_c:.2f})"
        )
        plotter.add_sample(fx_c, fy_c, fz_c, mx_c, my_c, mz_c)
        recorder.add_sample(fx_c, fy_c, fz_c, mx_c, my_c, mz_c)

    # Define callback for parser to print and plot the latest data
    client.parser.set_callback(on_sensor_data)

    try:
        # Streaming the data
        if client.send_command("GSD", ""):  # Start streaming
            streaming_thread = threading.Thread(target=client.stream_data, daemon=True)
            streaming_thread.start()

            # Run live plot window in the main thread
            plotter.start(interval_ms=100)

        ## Getting only one data packet
        # ft_arr = client.get_curr_data()

    except Exception as e:
        print(f"Error: {e}")
    finally:
        try:
            recorder.stop_and_save(save_path=ft_csv_path)
        except Exception as exc:
            print(f"[Recorder] Failed to save CSV: {exc}")
        client.close_tcp()
