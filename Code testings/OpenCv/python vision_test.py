import cv2
import numpy as np

def main():
    # '0' targets your laptop's default built-in webcam. 
    # Change to 1 or 2 if using an external USB camera.
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Camera active. Press 'q' in the video window to quit.")

    while True:
        # ret is a boolean (True/False) if the frame was grabbed successfully
        # frame is the actual image array
        ret, frame = cap.read()
        
        if not ret:
            print("Error: Failed to grab frame.")
            break
            
        # ==========================================
        # YOUR RAPID CODING SANDBOX GOES HERE
        # (e.g., color conversions, masks, contours)
        # ==========================================
        
        # Display the live feed in a window
        cv2.imshow("ROV Vision Test", frame)
        
        # The Kill Switch: Waits 1 millisecond for a key press.
        # If the 'q' key is pressed, break the loop.
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Clean up and close windows properly
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()