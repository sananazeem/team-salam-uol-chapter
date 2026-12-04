import cv2
import numpy as np

# ==========================================
# THE MOCK FLIGHT CONTROLLER
# ==========================================
# When you get your Pixhawk, we will replace the print statements
# inside this function with actual pymavlink commands!
def send_mock_movement(yaw_cmd, depth_cmd, forward_cmd):
    print(f"[TO PIXHAWK] -> {yaw_cmd} | {depth_cmd} | {forward_cmd}")


def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Camera active. Press 'q' in the video window to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        height, width, _ = frame.shape
        screen_center_x = int(width / 2)
        screen_center_y = int(height / 2)
        deadzone = 50 

        cv2.circle(frame, (screen_center_x, screen_center_y), 5, (255, 0, 0), -1)
            
        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Your tuned color bounds
        lower_bound = np.array([20, 100, 100])
        upper_bound = np.array([40, 255, 255])
        mask = cv2.inRange(hsv_frame, lower_bound, upper_bound)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Default commands if we lose sight of the target
        yaw_command = "YAW: STOP"
        depth_command = "DEPTH: HOLD"
        forward_command = "FORWARD: STOP (NO TARGET)"

        if len(contours) > 0:
            largest_contour = max(contours, key=cv2.contourArea)
            
            if cv2.contourArea(largest_contour) > 500:
                x, y, w, h = cv2.boundingRect(largest_contour)

                target_x = int(x + (w / 2))
                target_y = int(y + (h / 2))

                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.circle(frame, (target_x, target_y), 5, (0, 0, 255), -1)

                # ==========================================
                # THE LOGIC ENGINE (Yaw, Depth, and Distance)
                # ==========================================
                
                # 1. Horizontal Logic
                error_x = target_x - screen_center_x
                if error_x < -deadzone:
                    yaw_command = "YAW: TURN LEFT"
                elif error_x > deadzone:
                    yaw_command = "YAW: TURN RIGHT"
                else:
                    yaw_command = "YAW: CENTERED"

                # 2. Vertical Logic 
                error_y = target_y - screen_center_y
                if error_y < -deadzone:
                    depth_command = "DEPTH: ASCEND"
                elif error_y > deadzone:
                    depth_command = "DEPTH: DIVE"
                else:
                    depth_command = "DEPTH: CENTERED"

                # 3. Distance/Forward Logic (NEW!)
                # Calculate what percentage of the screen width the object takes up
                width_percentage = (w / width) * 100
                
                if width_percentage > 70:
                    # If the object takes up more than 70% of the screen, we are too close!
                    forward_command = "FORWARD: STOP (AT GATE)"
                elif yaw_command == "YAW: CENTERED" and depth_command == "DEPTH: CENTERED":
                    # Only drive forward if we are properly aimed at the center
                    forward_command = "FORWARD: FULL SPEED"
                else:
                    # If we are busy turning, drive forward slowly
                    forward_command = "FORWARD: SLOW SPEED"

        # Pass the decisions to our Mock Flight Controller
        send_mock_movement(yaw_command, depth_command, forward_command)

        # HUD Display
        cv2.putText(frame, yaw_command, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(frame, depth_command, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, forward_command, (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow("The Mask", mask)
        cv2.imshow("ROV Vision Test", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()