import argparse
import csv
import datetime
import importlib
import json
import os
import subprocess
import sys
import threading
import time
from collections import deque

import matplotlib.pyplot as plt

try:
	# When run as ROS2 package module
	from rfa_scooping.scripts.ft_sensor_spoon import M8128TCPClient
except Exception:
	try:
		# Backward-compatible path if running from older bite_transfer layout
		M8128TCPClient = importlib.import_module(
			"bite_transfer.bite_transfer.ft_sensor_spoon"
		).M8128TCPClient
	except Exception:
		# When run directly from this folder
		script_dir = os.path.dirname(os.path.abspath(__file__))
		if script_dir not in sys.path:
			sys.path.insert(0, script_dir)
		from ft_sensor_spoon import M8128TCPClient


def get_incremented_recording_path(directory, base_name, ext="csv"):
	"""
	Returns a unique file path by incrementing the filename if needed.
	"""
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


class LiveFTPlotter:
	def __init__(self, max_points=4000, window_seconds=20.0):
		self.max_points = max_points
		self.window_seconds = window_seconds
		self.data_lock = threading.Lock()
		self.start_time = None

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
		self.fig.suptitle("Live FT Sensor Readings (Recording Window)")
		self.fig.tight_layout()
		plt.ion()
		plt.show(block=False)

	def reset(self):
		with self.data_lock:
			self.start_time = time.time()
			self.timestamps.clear()
			self.fx.clear()
			self.fy.clear()
			self.fz.clear()
			self.mx.clear()
			self.my.clear()
			self.mz.clear()

	def add_sample(self, fx, fy, fz, mx, my, mz):
		with self.data_lock:
			if self.start_time is None:
				self.start_time = time.time()
			t = time.time() - self.start_time
			self.timestamps.append(t)
			self.fx.append(fx)
			self.fy.append(fy)
			self.fz.append(fz)
			self.mx.append(mx)
			self.my.append(my)
			self.mz.append(mz)

	def _update_axis(self, ax, x, y):
		if len(x) == 0:
			return

		x_max = x[-1]
		x_min = max(0.0, x_max - self.window_seconds)
		ax.set_xlim(x_min, max(self.window_seconds, x_max))

		visible_vals = [yi for xi, yi in zip(x, y) if xi >= x_min]
		if visible_vals:
			y_min = min(visible_vals)
			y_max = max(visible_vals)
			pad = 0.5 if abs(y_max - y_min) < 1e-9 else 0.1 * (y_max - y_min)
			ax.set_ylim(y_min - pad, y_max + pad)

	def refresh(self):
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

		self._update_axis(self.axes[0], x, fx)
		self._update_axis(self.axes[1], x, fy)
		self._update_axis(self.axes[2], x, fz)
		self._update_axis(self.axes[3], x, mx)
		self._update_axis(self.axes[4], x, my)
		self._update_axis(self.axes[5], x, mz)

		self.fig.canvas.draw_idle()

	def process_events(self):
		self.refresh()
		plt.pause(0.001)


def _write_json_atomic(path, payload):
	os.makedirs(os.path.dirname(path), exist_ok=True)
	tmp_path = f"{path}.tmp"
	with open(tmp_path, "w", encoding="utf-8") as f:
		json.dump(payload, f)
	os.replace(tmp_path, path)


def _read_json(path):
	if not path or not os.path.exists(path):
		return None
	try:
		with open(path, "r", encoding="utf-8") as f:
			return json.load(f)
	except Exception:
		return None


def send_video_command(control_file, command_seq, command, session_dir=None):
	command_seq += 1
	payload = {
		"seq": command_seq,
		"command": command,
		"timestamp": time.time(),
	}
	if session_dir is not None:
		payload["session_dir"] = session_dir
	_write_json_atomic(control_file, payload)
	return command_seq


def wait_video_status(status_file, min_seq, target_state, timeout_s):
	start_t = time.time()
	while time.time() - start_t < timeout_s:
		status = _read_json(status_file)
		if status is not None:
			if int(status.get("seq", -1)) >= int(min_seq) and status.get("state") == target_state:
				return True
		time.sleep(0.02)
	return False


def normalize_signal(signal):
	return signal.strip().upper()


def main():
	try:
		serial = importlib.import_module("serial")
	except ImportError as exc:
		raise ImportError("pyserial is required. Install with: pip install pyserial") from exc

	default_save_dir = os.path.normpath(
		os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "recordings")
	)

	parser = argparse.ArgumentParser(
		description="Start/stop FT recording with Arduino serial triggers and save to CSV."
	)
	parser.add_argument("--sensor-ip", default="192.168.1.108", help="SRI FT sensor IP")
	parser.add_argument("--sensor-port", type=int, default=4008, help="SRI FT sensor TCP port")
	parser.add_argument("--sensor-rate", type=int, default=200, help="SRI FT sensor sampling rate")

	parser.add_argument("--arduino-port", required=True, help="Arduino serial port (e.g. /dev/ttyACM0)")
	parser.add_argument("--baudrate", type=int, default=115200, help="Arduino serial baudrate")
	parser.add_argument("--serial-timeout", type=float, default=0.2, help="Serial read timeout in seconds")

	parser.add_argument("--start-signal", default="START", help="Serial token to start recording")
	parser.add_argument("--stop-signal", default="STOP", help="Serial token to stop recording")

	parser.add_argument(
		"--save-dir",
		default=default_save_dir,
		help="Directory where CSV/video is saved (default: <rfa_scooping>/data/recordings)",
	)
	parser.add_argument("--file-prefix", default="ft_sensor_data", help="CSV filename prefix")
	parser.add_argument(
		"--no-video",
		dest="record_video",
		action="store_false",
		help="Disable Orbbec RGB/Depth recording",
	)
	parser.add_argument(
		"--video-script",
		default=os.path.join(os.path.dirname(__file__), "pyorbeccsdk2", "video_recorder.py"),
		help="Path to video_recorder.py",
	)
	parser.add_argument(
		"--video-control-file",
		default=None,
		help="Path for control JSON sent to video recorder (default: <save-dir>/video_control.json)",
	)
	parser.add_argument(
		"--video-status-file",
		default=None,
		help="Path for status JSON written by video recorder (default: <save-dir>/video_status.json)",
	)
	parser.add_argument(
		"--video-ack-timeout",
		type=float,
		default=3.0,
		help="Seconds to wait for video START/STOP acknowledgement",
	)
	parser.add_argument("--video-fps", type=float, default=30.0, help="Saved MP4 FPS for video recorder")
	parser.add_argument(
		"--video-depth-preview-mode",
		choices=["continuous", "segmented"],
		default="continuous",
		help="Depth preview mode for Orbbec side-by-side window",
	)
	parser.add_argument(
		"--video-depth-band-mm",
		type=int,
		default=250,
		help="Depth band size in mm for segmented video preview mode",
	)
	parser.add_argument(
		"--no-video-preview",
		dest="video_preview",
		action="store_false",
		help="Disable Orbbec video preview window",
	)
	parser.set_defaults(record_video=True, video_preview=True)
	parser.add_argument(
		"--print-live",
		action="store_true",
		help="Print each FT sample to terminal while streaming",
	)
	parser.add_argument(
		"--zero-offset",
		type=bool,
		default=True,
		help="Enable zero offset correction"
	)
	args = parser.parse_args()

	start_signal = normalize_signal(args.start_signal)
	stop_signal = normalize_signal(args.stop_signal)

	recorder = FTSessionRecorder(save_directory=args.save_dir, file_prefix=args.file_prefix)
	plotter = LiveFTPlotter(max_points=4000, window_seconds=20.0)
	recording_event = threading.Event()
	video_proc = None
	video_command_seq = 0
	video_control_file = args.video_control_file or os.path.join(args.save_dir, "video_control.json")
	video_status_file = args.video_status_file or os.path.join(args.save_dir, "video_status.json")
	cycle_dir = None

	if args.record_video:
		try:
			video_cmd = [
				sys.executable,
				args.video_script,
				"--output-dir",
				args.save_dir,
				"--fps",
				str(args.video_fps),
				"--depth-preview-mode",
				args.video_depth_preview_mode,
				"--depth-band-mm",
				str(args.video_depth_band_mm),
				"--control-file",
				video_control_file,
				"--status-file",
				video_status_file,
			]
			if not args.video_preview:
				video_cmd.append("--no-preview")

			video_proc = subprocess.Popen(video_cmd)
			print(f"[Video] Spawned recorder process PID={video_proc.pid}")
			video_command_seq = send_video_command(video_control_file, video_command_seq, "STOP")
		except Exception as exc:
			raise RuntimeError(
				f"Failed to initialize Orbbec recorder: {exc}. Use --no-video to run FT-only mode."
			) from exc

	print("[Init] Connecting to FT sensor...")
	client = M8128TCPClient(args.sensor_ip, args.sensor_port, sampling_rate=args.sensor_rate, zero_offset=args.zero_offset if args.zero_offset else None)

	def on_sensor_data(fx, fy, fz, mx, my, mz):
		client.update_latest_data(fx, fy, fz, mx, my, mz)
		corrected = client.get_latest_data_with_offset()
		if corrected is None:
			return
		fx_c, fy_c, fz_c, mx_c, my_c, mz_c = corrected
		if recording_event.is_set():
			recorder.add_sample(fx_c, fy_c, fz_c, mx_c, my_c, mz_c)
			plotter.add_sample(fx_c, fy_c, fz_c, mx_c, my_c, mz_c)
		if args.print_live and recording_event.is_set():
			print(
				f"Force: ({fx_c:.3f}, {fy_c:.3f}, {fz_c:.3f}) | "
				f"Torque: ({mx_c:.3f}, {my_c:.3f}, {mz_c:.3f})"
			)

	client.parser.set_callback(on_sensor_data)

	print("[Init] Starting FT sensor stream...")
	if not client.send_command("GSD", ""):
		raise RuntimeError("Failed to start FT sensor stream with GSD command.")

	sensor_stream_thread = threading.Thread(target=client.stream_data, daemon=True)
	sensor_stream_thread.start()

	print(f"[Init] Opening Arduino serial port: {args.arduino_port} @ {args.baudrate}")
	ser = serial.Serial(args.arduino_port, args.baudrate, timeout=args.serial_timeout)
	# Give Arduino some time after opening serial
	time.sleep(1.0)
	ser.reset_input_buffer()
	time.sleep(0.2)
	ser.reset_input_buffer()

	print("\n[Ready] Waiting for START signal from Arduino...")
	print(f"        START token: '{start_signal}'")
	print(f"        STOP token : '{stop_signal}'")

	try:
		while True:
			plotter.process_events()

			raw = ser.readline()
			if not raw:
				continue

			try:
				message = normalize_signal(raw.decode("utf-8", errors="ignore"))
			except Exception:
				continue

			if not message:
				continue

			if not recording_event.is_set() and message == start_signal:
				print(f"[Arduino] Received start signal: {message}")
				cycle_stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
				cycle_dir = os.path.join(args.save_dir, f"session_{cycle_stamp}")
				os.makedirs(cycle_dir, exist_ok=True)

				if video_proc is not None:
					video_command_seq = send_video_command(
						video_control_file,
						video_command_seq,
						"START",
						session_dir=cycle_dir,
					)
					acked = wait_video_status(
						video_status_file,
						video_command_seq,
						"recording",
						args.video_ack_timeout,
					)
					if not acked:
						print("[Warn] Video recorder did not ack START in time; proceeding with FT start.")

				start_time = time.time()
				plotter.reset()
				recorder.start(start_time=start_time)
				recording_event.set()
				print(f"[State] Recording... waiting for stop signal. Cycle dir: {cycle_dir}")
				continue

			if recording_event.is_set() and message == stop_signal:
				print(f"[Arduino] Received stop signal: {message}")
				recording_event.clear()
				if video_proc is not None:
					video_command_seq = send_video_command(video_control_file, video_command_seq, "STOP")

				ft_csv_path = None
				if cycle_dir is not None:
					ft_csv_path = os.path.join(cycle_dir, f"{args.file_prefix}.csv")
				ft_saved_path = recorder.stop_and_save(save_path=ft_csv_path)
				if video_proc is not None:
					acked = wait_video_status(
						video_status_file,
						video_command_seq,
						"idle",
						args.video_ack_timeout,
					)
					if not acked:
						print("[Warn] Video recorder did not ack STOP in time.")

				print(f"[Done] FT saved: {ft_saved_path}")
				if cycle_dir is not None:
					print(f"[Done] Video RGB MP4: {os.path.join(cycle_dir, 'rgb.mp4')}")
					print(f"[Done] Video Depth MP4: {os.path.join(cycle_dir, 'depth.mp4')}")
				print("[Done] Recording cycle complete. Waiting for next START signal.")
				continue

	except KeyboardInterrupt:
		print("\n[Exit] KeyboardInterrupt received.")
		if recording_event.is_set():
			recording_event.clear()
			if video_proc is not None:
				video_command_seq = send_video_command(video_control_file, video_command_seq, "STOP")
			ft_csv_path = None
			if cycle_dir is not None:
				ft_csv_path = os.path.join(cycle_dir, f"{args.file_prefix}.csv")
			recorder.stop_and_save(save_path=ft_csv_path)
	finally:
		try:
			ser.close()
		except Exception:
			pass
		plt.close("all")
		if video_proc is not None:
			try:
				video_proc.terminate()
			except Exception:
				pass
		client.close_tcp()


if __name__ == "__main__":
	main()
