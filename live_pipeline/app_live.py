# live_pipeline/app_live.py
import argparse
import time
import cv2
from ultralytics import YOLO

def parse_args():
    p = argparse.ArgumentParser("CCTV 3.0 Live")
    p.add_argument("--source", type=str, default="0", help="0=webcam, or RTSP/HTTP/MP4 path")
    p.add_argument("--model", type=str, default="yolov8n.pt", help="YOLO model path or name")
    p.add_argument("--conf", type=float, default=0.4, help="confidence threshold")
    p.add_argument("--show", action="store_true", help="show window with detections")
    return p.parse_args()

def main():
    args = parse_args()

    # Load model (nano for speed on laptop)
    model = YOLO(args.model)

    # Open video source (webcam if "0")
    src = 0 if args.source == "0" else args.source
    
def open_capture(source):
    # Try AVFoundation first (macOS)
    try:
        cap = cv2.VideoCapture(0 if source == "0" else source, cv2.CAP_AVFOUNDATION)
        if cap.isOpened():
            return cap
        cap.release()
    except:
        pass

    # Fallback backend
    cap = cv2.VideoCapture(0 if source == "0" else source)
    return cap

cap = open_capture(args.source)
if not cap or not cap.isOpened():
    raise RuntimeError(f"Could not open source: {args.source}")

    last_t = time.time()
    win = "CCTV 3.0 — Live"
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # Inference (returns list of Results)
            # stream=True yields generator; here we do single call per frame for clarity
            results = model.predict(frame, conf=args.conf, verbose=False)

            # Draw annotations
            if results:
                annotated = results[0].plot()  # ultralytics draws boxes/classes
            else:
                annotated = frame

            # FPS overlay
            now = time.time()
            fps = 1.0 / max(1e-6, (now - last_t))
            last_t = now
            cv2.putText(annotated, f"FPS: {fps:.1f}", (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

            if args.show:
                cv2.imshow(win, annotated)
                # Press q to quit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

    finally:
        cap.release()
        if args.show:
            cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

