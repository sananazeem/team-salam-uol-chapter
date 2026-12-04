import time
from pymavlink import mavutil

# 1. Connect to the second SITL stream you created in the terminal
print("Connecting to SITL on port 14551...")
master = mavutil.mavlink_connection('udp:127.0.0.1:14551')
master.wait_heartbeat()
print("Heartbeat detected! Connected to Virtual Sub.")

# 2. Switch to GUIDED mode (Required for position/velocity control)
mode = 'GUIDED'
mode_id = master.mode_mapping()[mode]
master.mav.set_mode_send(
    master.target_system,
    mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
    mode_id
)
print("Switched to GUIDED mode.")
time.sleep(1)

# 3. Arm the vehicle
master.arducopter_arm()
master.motors_armed_wait()
print("Thrusters Armed!")
time.sleep(1)

# 4. Function to send velocity commands relative to the vehicle's nose
def send_velocity_cmd(vx, vy, vz):
    # MAV_FRAME_BODY_OFFSET_NED ensures velocities are relative to the vehicle's current heading. 
    # Positive X is forward, Positive Y is right, Positive Z is down.
    master.mav.set_position_target_local_ned_send(
        0, 
        master.target_system, master.target_component,
        mavutil.mavlink.MAV_FRAME_BODY_OFFSET_NED, 
        0b0000111111000111, # Bitmask to ignore position/accel and only use velocity
        0, 0, 0, # x, y, z positions (ignored)
        vx, vy, vz, # x, y, z velocity in m/s 
        0, 0, 0, # x, y, z acceleration (ignored)
        0, 0)    # yaw, yaw_rate (ignored)

# 5. The Main Control Loop
try:
    print("Beginning movement loop... Watch QGroundControl!")
    while True:
        # --- THIS IS WHERE YOLO GOES ---
        # Instead of these hardcoded numbers, your YOLO center detection
        # logic will calculate the pixel error and generate vx, vy, vz
        
        # Example: Move forward at 0.5 m/s and strafe right at 0.2 m/s
        send_velocity_cmd(0.5, 0.2, 0) 
        
        # Commands must be sent continuously (at least 1Hz) to maintain GUIDED mode
        time.sleep(0.5) 

except KeyboardInterrupt:
    print("Disarming...")
    master.arducopter_disarm()