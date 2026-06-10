import cv2
import mediapipe as mp
import math

# Input source (0 = webcam OR "video.mp4")
video_source = "01.mp4"

cap = cv2.VideoCapture(video_source)

# Check if camera/video opened
if not cap.isOpened():
    print("Error: Camera or video not detected!")
    exit()

# Function to calculate angle
def calculate_angle(a, b, c):
    angle = math.degrees(
        math.atan2(c[1] - b[1], c[0] - b[0]) -
        math.atan2(a[1] - b[1], a[0] - b[0])
    )
    angle = abs(angle)
    if angle > 180:
        angle = 360 - angle
    return angle

# MediaPipe setup
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

with mp_pose.Pose(min_detection_confidence=0.5,
                  min_tracking_confidence=0.5) as pose:

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        # Mirror view
        #frame = cv2.flip(frame, 1)

        h, w = frame.shape[:2]

        # Convert to RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Pose detection
        results = pose.process(rgb)

        if results.pose_landmarks:

            # Draw skeleton
            mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS
            )

            landmarks = results.pose_landmarks.landmark

            # Get pixel coordinates
            def get_point(i):
                return [int(landmarks[i].x * w), int(landmarks[i].y * h)]

            # Elbow angles
            left_elbow = calculate_angle(get_point(11), get_point(13), get_point(15))
            right_elbow = calculate_angle(get_point(12), get_point(14), get_point(16))

            # Knee angles
            left_knee = calculate_angle(get_point(23), get_point(25), get_point(27))
            right_knee = calculate_angle(get_point(24), get_point(26), get_point(28))

            # Display angles
            cv2.putText(frame, str(int(left_elbow)), tuple(get_point(13)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)

            cv2.putText(frame, str(int(right_elbow)), tuple(get_point(14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)

            cv2.putText(frame, str(int(left_knee)), tuple(get_point(25)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)

            cv2.putText(frame, str(int(right_knee)), tuple(get_point(26)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)

        else:
            cv2.putText(frame, "No Pose Detected",
                        (50, 50), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0, 0, 255), 2)

        # Show output
        display = cv2.resize(frame, (960, 540))
        cv2.imshow("Pose Estimation", display)

        # Exit controls
        key = cv2.waitKey(1) & 0xFF

        if key == 27 or key == ord('q'):
            break

        if cv2.getWindowProperty("Pose Estimation", cv2.WND_PROP_VISIBLE) < 1:
            break

# Cleanup
cap.release()
cv2.destroyAllWindows()