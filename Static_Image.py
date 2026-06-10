import cv2
import mediapipe as mp

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5)

mp_drawing = mp.solutions.drawing_utils

image = cv2.imread("01.jpg")

if image is None:
    print("Error: Image not found")
    exit()

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
results = pose.process(image_rgb)

if results.pose_landmarks:
    print("Pose landmarks detected!")

    h, w = image.shape[:2]

    # Create two separate outputs
    dots_image = image.copy()
    skeleton_image = image.copy()

    # Draw only dots
    for idx, landmark in enumerate(results.pose_landmarks.landmark):
        if landmark.visibility > 0.5:
            cx, cy = int(landmark.x * w), int(landmark.y * h)

            print(f"Landmark {idx}: ({cx}, {cy})")

            cv2.circle(dots_image, (cx, cy), 5, (0, 255, 0), -1)

    # Draw skeleton (lines + joints)
    mp_drawing.draw_landmarks(
        skeleton_image,
        results.pose_landmarks,
        mp_pose.POSE_CONNECTIONS
    )

    # Resize for display
    dots_display = cv2.resize(dots_image, (700, 500))
    skeleton_display = cv2.resize(skeleton_image, (700, 500))

    # Add window resize control
    cv2.namedWindow("Pose Keypoints (Dots Only)", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Pose Skeleton", cv2.WINDOW_NORMAL)

    # Show both windows
    cv2.imshow("Pose Keypoints (Dots Only)", dots_display)
    cv2.imshow("Pose Skeleton", skeleton_display)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

else:
    print("No pose detected.")

pose.close()