import argparse
import datetime
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

from pyorbbecsdk import *

try:
	from rfa_scooping.scripts.pyorbeccsdk2.utils import frame_to_bgr_image
except Exception:
	try:
		# Backward-compatible path if running from older bite_transfer layout
		from bite_transfer.bite_transfer.pyorbeccsdk2.utils import frame_to_bgr_image
	except Exception:
		# Allows running as a plain script from this folder
		this_dir = Path(__file__).resolve().parent
		if str(this_dir) not in sys.path:
			sys.path.insert(0, str(this_dir))
		from utils import frame_to_bgr_image


ESC_KEY = 27
MIN_DEPTH_MM = 20
MAX_DEPTH_MM = 10000
DEPTH_BAND_COLORS = np.array(
	[
		[255, 0, 0],
		[255, 128, 0],
		[255, 255, 0],
		[128, 255, 0],
		[0, 255, 0],
		[0, 255, 128],
		[0, 255, 255],
		[0, 128, 255],
		[0, 0, 255],
		[128, 0, 255],
	],
	dtype=np.uint8,
)


def build_output_paths(output_dir: Path, session_name: str):
	timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
	session_dir = output_dir / f"{session_name}_{timestamp}"
	rgb_jpg_dir = session_dir / "rgb_jpg"
	depth_jpg_dir = session_dir / "depth_jpg"
	rgb_jpg_dir.mkdir(parents=True, exist_ok=True)
	depth_jpg_dir.mkdir(parents=True, exist_ok=True)

	rgb_mp4 = session_dir / "rgb.mp4"
	depth_mp4 = session_dir / "depth.mp4"
	return session_dir, rgb_mp4, depth_mp4, rgb_jpg_dir, depth_jpg_dir


def write_json_atomic(path: Path, payload: dict):
	path.parent.mkdir(parents=True, exist_ok=True)
	tmp = path.with_suffix(path.suffix + ".tmp")
	with tmp.open("w", encoding="utf-8") as f:
		json.dump(payload, f)
	os.replace(tmp, path)


def read_json(path: Path):
	if path is None or not path.exists():
		return None
	try:
		with path.open("r", encoding="utf-8") as f:
			return json.load(f)
	except Exception:
		return None


def depth_to_mm(depth_frame):
	if depth_frame.get_format() != OBFormat.Y16:
		return None

	height = depth_frame.get_height()
	width = depth_frame.get_width()
	scale = depth_frame.get_depth_scale()

	depth_data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16).reshape((height, width))
	depth_mm = depth_data.astype(np.float32) * scale
	depth_mm = np.where(
		(depth_mm > MIN_DEPTH_MM) & (depth_mm < MAX_DEPTH_MM),
		depth_mm,
		0,
	)
	return depth_mm


def depth_to_continuous_colormap(depth_mm):
	depth_16u = depth_mm.astype(np.uint16)
	depth_8u = cv2.normalize(depth_16u, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
	return cv2.applyColorMap(depth_8u, cv2.COLORMAP_JET)


def depth_to_segmented_colormap(depth_mm, band_mm):
	segmented = np.zeros((depth_mm.shape[0], depth_mm.shape[1], 3), dtype=np.uint8)
	valid = depth_mm > 0
	if not np.any(valid):
		return segmented

	band_idx = ((depth_mm - MIN_DEPTH_MM) // max(1, band_mm)).astype(np.int32)
	band_idx = np.clip(band_idx, 0, len(DEPTH_BAND_COLORS) - 1)
	segmented[valid] = DEPTH_BAND_COLORS[band_idx[valid]]
	return segmented


def main():
	default_output_dir = str(Path(__file__).resolve().parents[2] / "data" / "recordings")

	parser = argparse.ArgumentParser(
		description="Record RGB/depth to MP4+JPG. Optional START/STOP control via JSON file."
	)
	parser.add_argument(
		"--output-dir",
		default=default_output_dir,
		help="Base output directory (default: <rfa_scooping>/data/recordings)",
	)
	parser.add_argument("--session-name", default="orbbec_capture", help="Session name prefix")
	parser.add_argument("--fps", type=float, default=30.0, help="Output MP4 FPS")
	parser.add_argument(
		"--depth-preview-mode",
		choices=["continuous", "segmented"],
		default="continuous",
		help="Depth preview mode",
	)
	parser.add_argument("--depth-band-mm", type=int, default=250, help="Band size for segmented preview")
	parser.add_argument("--no-preview", dest="show_preview", action="store_false", help="Disable GUI")
	parser.add_argument("--control-file", default=None, help="JSON command file: START/STOP with seq")
	parser.add_argument("--status-file", default=None, help="JSON ack/status file")
	parser.add_argument("--jpg-every", type=int, default=1, help="Save JPG every N frames")
	parser.set_defaults(show_preview=True)
	args = parser.parse_args()

	args.jpg_every = max(1, int(args.jpg_every))
	output_dir = Path(args.output_dir).expanduser().resolve()
	control_file = Path(args.control_file).expanduser().resolve() if args.control_file else None
	status_file = Path(args.status_file).expanduser().resolve() if args.status_file else None

	pipeline = Pipeline()
	config = Config()

	enabled_streams = 0
	sensor_list = pipeline.get_device().get_sensor_list()
	for i in range(len(sensor_list)):
		sensor_type = sensor_list[i].get_type()
		sensor_name = str(sensor_type).upper()
		is_depth = "DEPTH" in sensor_name
		is_color = "COLOR" in sensor_name and "LEFT" not in sensor_name and "RIGHT" not in sensor_name
		if not (is_color or is_depth):
			continue
		try:
			config.enable_stream(sensor_type)
			enabled_streams += 1
		except Exception:
			continue

	if enabled_streams == 0:
		raise RuntimeError("Could not enable COLOR/DEPTH streams on this device")

	pipeline.start(config)

	if args.show_preview:
		cv2.namedWindow("RGB + Depth Recorder", cv2.WINDOW_NORMAL)
		cv2.resizeWindow("RGB + Depth Recorder", 960, 1080)

	rgb_writer = None
	depth_writer = None
	frame_idx = 0
	recording = False
	last_control_seq = -1
	session_dir = None
	rgb_mp4 = None
	depth_mp4 = None
	rgb_jpg_dir = None
	depth_jpg_dir = None

	def set_status(seq, state):
		if status_file is None:
			return
		payload = {
			"seq": int(seq),
			"state": state,
			"frame_idx": int(frame_idx),
			"timestamp": datetime.datetime.now().isoformat(timespec="milliseconds"),
		}
		if session_dir is not None:
			payload["session_dir"] = str(session_dir)
		write_json_atomic(status_file, payload)

	def release_writers():
		nonlocal rgb_writer, depth_writer
		if rgb_writer is not None:
			rgb_writer.release()
			rgb_writer = None
		if depth_writer is not None:
			depth_writer.release()
			depth_writer = None

	def start_cycle(target_dir: Path):
		nonlocal session_dir, rgb_mp4, depth_mp4, rgb_jpg_dir, depth_jpg_dir, frame_idx, recording
		session_dir = target_dir
		rgb_mp4 = session_dir / "rgb.mp4"
		depth_mp4 = session_dir / "depth.mp4"
		rgb_jpg_dir = session_dir / "rgb_jpg"
		depth_jpg_dir = session_dir / "depth_jpg"
		rgb_jpg_dir.mkdir(parents=True, exist_ok=True)
		depth_jpg_dir.mkdir(parents=True, exist_ok=True)
		release_writers()
		frame_idx = 0
		recording = True
		print(f"[Video] START -> {session_dir}")

	def stop_cycle():
		nonlocal recording
		recording = False
		release_writers()
		print(f"[Video] STOP -> frames saved: {frame_idx}")

	if control_file is None:
		session_dir, rgb_mp4, depth_mp4, rgb_jpg_dir, depth_jpg_dir = build_output_paths(output_dir, args.session_name)
		recording = True
		print(f"Recording started. Output folder: {session_dir}")
	else:
		print(f"Control mode enabled. Waiting for START via: {control_file}")
		set_status(last_control_seq, "idle")

	print("Press Ctrl+C (or q/ESC in preview windows) to stop.")

	try:
		while True:
			if control_file is not None:
				cmd = read_json(control_file)
				if cmd is not None:
					seq = int(cmd.get("seq", -1))
					if seq > last_control_seq:
						last_control_seq = seq
						command = str(cmd.get("command", "")).upper()
						if command == "START" and cmd.get("session_dir"):
							start_cycle(Path(cmd["session_dir"]).expanduser().resolve())
							set_status(last_control_seq, "recording")
						elif command == "STOP":
							stop_cycle()
							set_status(last_control_seq, "idle")

			frames = pipeline.wait_for_frames(1000)
			if frames is None:
				continue

			color_frame = frames.get_color_frame()
			depth_frame = frames.get_depth_frame()
			if color_frame is None or depth_frame is None:
				continue

			rgb_image = frame_to_bgr_image(color_frame)
			if rgb_image is None:
				continue

			depth_mm = depth_to_mm(depth_frame)
			if depth_mm is None:
				continue

			depth_image = depth_to_continuous_colormap(depth_mm)

			if recording and rgb_writer is None:
				rgb_h, rgb_w = rgb_image.shape[:2]
				depth_h, depth_w = depth_image.shape[:2]
				fourcc = cv2.VideoWriter_fourcc(*"mp4v")
				rgb_writer = cv2.VideoWriter(str(rgb_mp4), fourcc, args.fps, (rgb_w, rgb_h))
				depth_writer = cv2.VideoWriter(str(depth_mp4), fourcc, args.fps, (depth_w, depth_h))
				if not rgb_writer.isOpened() or not depth_writer.isOpened():
					raise RuntimeError("Failed to open MP4 writer(s).")

			if recording and rgb_writer is not None and depth_writer is not None:
				rgb_writer.write(rgb_image)
				depth_writer.write(depth_image)
				if frame_idx % args.jpg_every == 0:
					rgb_jpg_path = rgb_jpg_dir / f"rgb_{frame_idx:06d}.jpg"
					depth_jpg_path = depth_jpg_dir / f"depth_{frame_idx:06d}.jpg"
					cv2.imwrite(str(rgb_jpg_path), rgb_image)
					cv2.imwrite(str(depth_jpg_path), depth_image)

			if args.show_preview:
				if args.depth_preview_mode == "segmented":
					depth_preview = depth_to_segmented_colormap(depth_mm, args.depth_band_mm)
				else:
					depth_preview = depth_image

				rgb_h, rgb_w = rgb_image.shape[:2]
				depth_h, depth_w = depth_preview.shape[:2]
				if depth_h != rgb_h or depth_w != rgb_w:
					depth_preview = cv2.resize(depth_preview, (rgb_w, rgb_h), interpolation=cv2.INTER_NEAREST)

				combined = np.vstack((rgb_image, depth_preview))
				cv2.imshow("RGB + Depth Recorder", combined)
				if cv2.waitKey(1) in [ord("q"), ESC_KEY]:
					if control_file is not None:
						stop_cycle()
						set_status(last_control_seq, "idle")
					break

			if recording:
				frame_idx += 1

	except KeyboardInterrupt:
		pass
	finally:
		release_writers()
		pipeline.stop()
		cv2.destroyAllWindows()

	if session_dir is not None:
		print(f"Saved {frame_idx} frames")
		print(f"RGB MP4   : {rgb_mp4}")
		print(f"Depth MP4 : {depth_mp4}")
		print(f"RGB JPGs  : {rgb_jpg_dir}")
		print(f"Depth JPGs: {depth_jpg_dir}")


if __name__ == "__main__":
	main()
