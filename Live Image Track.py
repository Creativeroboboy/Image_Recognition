import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Run YOLO object detection on a live stream")
    parser.add_argument("--source", type=int, default=0, help="Camera index to open")
    parser.add_argument("--conf", type=float, default=0.30, help="Detection confidence threshold")
    parser.add_argument("--headless", action="store_true", help="Save annotated frames instead of showing a GUI window")
    parser.add_argument("--output-dir", default="outputs/live_track", help="Folder to save frames when headless mode is active")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after this many frames (0 = run indefinitely)")
    return parser.parse_args()


def save_frame(frame, output_dir: Path, frame_index: int):
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"frame_{frame_index:06d}.jpg"
    if cv2.imwrite(str(output_path), frame):
        print(f"Saved {output_path}")
    else:
        print(f"Failed to save {output_path}")


def process_video_stream():
    args = parse_args()

    # Load pre-trained model
    model = YOLO("yolo11n.pt")

    cap = cv2.VideoCapture(args.source)

    if not cap.isOpened():
        print(f"Error: Could not open video source index {args.source}")
        return

    window_name = "Ultralytics YOLO Live Tracking"
    output_dir = Path(args.output_dir)
    frame_index = 0
    print("Streaming initialized. Press 'q' to exit when a window is available.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Video stream finished or hardware disconnected.")
                break

            results = model.predict(source=frame, conf=args.conf, verbose=False)[0]

            for box in results.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                confidence = float(box.conf[0])
                label = model.names[int(box.cls[0])]

                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(
                    frame,
                    f"{label} {confidence:.2f}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 0, 0),
                    2,
                )

            frame_index += 1

            if args.headless:
                save_frame(frame, output_dir, frame_index)
            else:
                try:
                    cv2.imshow(window_name, frame)
                except cv2.error:
                    print("GUI display is unavailable; switching to headless frame saving.")
                    save_frame(frame, output_dir, frame_index)
                    args.headless = True

            if args.headless:
                if args.max_frames and frame_index >= args.max_frames:
                    break
            else:
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    process_video_stream()