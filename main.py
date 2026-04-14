import cv2
import numpy as np
from datetime import datetime
import os

def apply_sepia(frame):
    """Applies a vintage sepia color filter to the BGR frame."""
    sepia_kernel = np.array([
        [0.131, 0.534, 0.272],
        [0.168, 0.686, 0.349],
        [0.189, 0.769, 0.393]
    ])
    
    # Convert to float to prevent clipping during transform
    frame = np.array(frame, dtype=np.float32) / 255.0
    
    # Apply matrix transform
    sepia = cv2.transform(frame, sepia_kernel)
    
    # Clip values and convert back to uint8
    sepia = np.clip(sepia, 0, 1.0)
    sepia = np.array(sepia * 255, dtype=np.uint8)
    return sepia

def add_noise(frame, amount=0.03):
    """Adds artificial grain/noise to simulate vintage film."""
    noise = np.random.randn(*frame.shape) * 255 * amount
    noisy = frame + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)

def apply_vignette(frame):
    """Darkens the corners of the image for a classic analog camera feel."""
    rows, cols = frame.shape[:2]
    
    # Generate vignette mask using Gaussian kernels
    X_resultant_kernel = cv2.getGaussianKernel(cols, cols/1.5)
    Y_resultant_kernel = cv2.getGaussianKernel(rows, rows/1.5)
    
    kernel = Y_resultant_kernel * X_resultant_kernel.T
    mask = kernel / np.max(kernel) # Normalize to 0-1
    
    # Apply mask
    for i in range(3):
        frame[:, :, i] = frame[:, :, i] * mask
        
    return frame.astype(np.uint8)

def create_polaroid_frame(photo, face_rects=[]):
    """
    Takes a BGR photo and wraps it in a Polaroid-style frame.
    Draws face bounding boxes on the photo.
    """
    ph, pw = photo.shape[:2]
    
    # Frame dimensions
    top_border = 40
    side_border = 40
    bottom_border = 160
    
    # Create white canvas (slightly off-white for vintage look)
    H = ph + top_border + bottom_border
    W = pw + 2 * side_border
    canvas = np.ones((H, W, 3), dtype=np.uint8)
    canvas[:] = (245, 248, 245) # BGR
    
    # Draw face rectangles on the photo
    for (x, y, w, h) in face_rects:
        # Draw a custom framing box instead of a basic rectangle
        l = min(w, h) // 4
        thickness = 2
        color = (220, 220, 220) # Light gray
        
        # Top-left
        cv2.line(photo, (x, y), (x+l, y), color, thickness)
        cv2.line(photo, (x, y), (x, y+l), color, thickness)
        # Top-right
        cv2.line(photo, (x+w, y), (x+w-l, y), color, thickness)
        cv2.line(photo, (x+w, y), (x+w, y+l), color, thickness)
        # Bottom-left
        cv2.line(photo, (x, y+h), (x+l, y+h), color, thickness)
        cv2.line(photo, (x, y+h), (x, y+h-l), color, thickness)
        # Bottom-right
        cv2.line(photo, (x+w, y+h), (x+w-l, y+h), color, thickness)
        cv2.line(photo, (x+w, y+h), (x+w, y+h-l), color, thickness)
        
        # Add "FACE DETECTED" small text above the box
        cv2.putText(photo, "FACE", (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    # Paste photo onto canvas
    canvas[top_border:top_border+ph, side_border:side_border+pw] = photo
    
    # Add text to bottom border
    font = cv2.FONT_HERSHEY_SCRIPT_SIMPLEX
    date_str = datetime.now().strftime("%B %d, %Y")
    
    text = f"Memories {date_str}"
    text_size = cv2.getTextSize(text, font, 1.2, 2)[0]
    
    text_x = (W - text_size[0]) // 2
    # Vertically center in the bottom border area
    text_y = H - bottom_border + ((bottom_border + text_size[1]) // 2)
    
    # Draw text in a dark fading ink style
    cv2.putText(canvas, text, (text_x, text_y), font, 1.2, (60, 60, 70), 2, cv2.LINE_AA)
    
    return canvas

def main():
    print("Initializing webcam...")
    cap = cv2.VideoCapture(0)
    
    # Load standard OpenCV Haar Cascade for face detection
    cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    face_cascade = cv2.CascadeClassifier(cascade_path)
    
    if not cap.isOpened():
        print("Error: Could not access the webcam. Make sure another program isn't using it.")
        return
        
    print("\n--- OpenCV Polaroid Face Detector ---")
    print("Controls:")
    print("  'q' or ESC : Quit the application")
    print("  's'        : Save a snapshot to the current directory")
    print("---------------------------------------")

    # Set somewhat smaller resolution to maintain a reasonable UI window size
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break
            
        # Mirror the frame to behave like a normal mirror/webcam
        frame = cv2.flip(frame, 1)
        
        # 1. Face Detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces (tweak scaleFactor and minNeighbors as needed)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
        
        # 2. Apply Filters (Sepia -> Vignette -> Noise)
        sepia_frame = apply_sepia(frame)
        vignette_frame = apply_vignette(sepia_frame)
        noisy_frame = add_noise(vignette_frame, amount=0.035)
        
        # 3. Create Polaroid Layout
        polaroid = create_polaroid_frame(noisy_frame, faces)
        
        # 4. Display the result
        cv2.imshow('Polaroid Face Detector', polaroid)
        
        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key in [ord('q'), 27]: # 'q' or ESC
            break
        elif key == ord('s'):
            filename = f"polaroid_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(filename, polaroid)
            print(f"Snapshot saved: {os.path.abspath(filename)}")

    # Cleanup
    print("Closing camera...")
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
