import cv2
import numpy as np
import os
import time
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

def find_screen(frame):
    """
    Finds the largest 4-point polygon in the frame.
    Returns the coordinates of the 4 points if found, else None.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    max_area = 0
    screen_cnt = None
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 1000:  # Threshold to filter out noise
            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
            if len(approx) == 4 and area > max_area:
                max_area = area
                screen_cnt = approx

    if screen_cnt is not None:
        return screen_cnt.reshape(4, 2)
    return None

def order_points(pts):
    """
    Order points: top-left, top-right, bottom-right, bottom-left.
    """
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def apply_perspective_transform(image, pts):
    """
    Apply perspective transform to crop and flatten the screen.
    """
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))

    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))

    # We force to standard aspect ratio for video output if needed later,
    # but for now we warp to the bounding box dimensions
    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))

    # Optional: Resize to a standard video resolution (e.g., 1280x720) to maintain consistent output video size
    warped = cv2.resize(warped, (1280, 720))
    return warped

def apply_clahe(image):
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    to the lightness channel of the image to improve text visibility.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)

    limg = cv2.merge((cl, a, b))
    final = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    return final

def process_video(input_path, output_path):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"Error opening video file: {input_path}")
        return

    # Assuming 1280x720 output from apply_perspective_transform
    out_width = 1280
    out_height = 720
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps: # Check for nan or 0
        fps = 30.0

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (out_width, out_height))

    last_screen_cnt = None

    # Use full frame fallback if we never detect a screen
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fallback_cnt = np.array([
        [0, 0],
        [frame_width - 1, 0],
        [frame_width - 1, frame_height - 1],
        [0, frame_height - 1]
    ], dtype="float32")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        screen_cnt = find_screen(frame)

        if screen_cnt is not None:
            last_screen_cnt = screen_cnt
            pts = screen_cnt
        elif last_screen_cnt is not None:
            pts = last_screen_cnt
        else:
            # If no screen detected yet, just use the full frame
            pts = fallback_cnt

        warped = apply_perspective_transform(frame, pts)
        enhanced = apply_clahe(warped)

        out.write(enhanced)

    cap.release()
    out.release()
    print(f"Finished processing: {output_path}")

class VideoHandler(FileSystemEventHandler):
    def __init__(self, input_dir, output_dir):
        self.input_dir = input_dir
        self.output_dir = output_dir

    def on_created(self, event):
        if not event.is_directory and event.src_path.lower().endswith('.mp4'):
            print(f"New video detected: {event.src_path}")

            # Wait a short bit to ensure the file is fully written before processing
            time.sleep(1)

            filename = os.path.basename(event.src_path)
            output_path = os.path.join(self.output_dir, f"processed_{filename}")

            try:
                process_video(event.src_path, output_path)
            except Exception as e:
                print(f"Error processing video {filename}: {e}")

if __name__ == '__main__':
    INPUT_DIR = "input"
    OUTPUT_DIR = "output"

    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Monitoring '{INPUT_DIR}' directory for new .mp4 files...")

    event_handler = VideoHandler(INPUT_DIR, OUTPUT_DIR)
    observer = Observer()
    observer.schedule(event_handler, INPUT_DIR, recursive=False)
    observer.start()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()
