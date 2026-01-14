import cv2
import mediapipe as mp
import numpy as np
import csv
import copy
import itertools
import tensorflow as tf
import time
import os

# Define model path
model_path = 'model/keypoint_classifier/keypoint_classifier.tflite'
model_available = False

# Some Constants
detection_confidence = 0.5
STABILITY_CHECK_SECONDS = 3.0  # Wait 3 seconds of stable gestures before adding to running_total

# Check if model exists and Load TFLite model
if os.path.exists(model_path):
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    model_available = True
    print("Model loaded successfully")
else:
    print(f"Model file '{model_path}' not found. Please collect data by pressing 'k' and train the model first.")

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def calc_bounding_rect(image, landmarks):
    image_width, image_height = image.shape[1], image.shape[0]
    landmark_array = np.empty((0, 2), int)
    for landmark in landmarks.landmark:
        landmark_x = min(int(landmark.x * image_width), image_width - 1)
        landmark_y = min(int(landmark.y * image_height), image_height - 1)
        landmark_array = np.append(landmark_array, [[landmark_x, landmark_y]], axis=0)
    x, y, w, h = cv2.boundingRect(landmark_array)
    padding = 20
    return [max(0, x - padding), max(0, y - padding), 
            min(image_width, x + w + padding), min(image_height, y + h + padding)]

def calc_landmark_list(image, landmarks):
    image_width, image_height = image.shape[1], image.shape[0]
    landmark_point = []
    for landmark in landmarks.landmark:
        landmark_x = min(int(landmark.x * image_width), image_width - 1)
        landmark_y = min(int(landmark.y * image_height), image_height - 1)
        landmark_point.append([landmark_x, landmark_y])
    return landmark_point

def pre_process_landmark(landmark_list):
    temp_landmark_list = copy.deepcopy(landmark_list)
    base_x, base_y = 0, 0
    for index, landmark_point in enumerate(temp_landmark_list):
        if index == 0:
            base_x, base_y = landmark_point[0], landmark_point[1]
        temp_landmark_list[index][0] -= base_x
        temp_landmark_list[index][1] -= base_y
    temp_landmark_list = list(itertools.chain.from_iterable(temp_landmark_list))
    max_value = max(list(map(abs, temp_landmark_list)), default=1)
    temp_landmark_list = [n / max_value for n in temp_landmark_list]
    return temp_landmark_list

def draw_bounding_rect(image, brect):
    cv2.rectangle(image, (brect[0], brect[1]), (brect[2], brect[3]), (0, 255, 0), 2)
    return image

def draw_info_text(image, brect, hand_label, value):
    # Display tens for left hand, units for right hand
    if hand_label == 'Left':
        text = f"{hand_label} Hand: {value}"
    else:
        text = f"{hand_label} Hand: {value}"
    text_size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    text_x = brect[0]
    text_y = brect[1] - 10
    cv2.rectangle(image, (text_x, text_y - text_size[1] - 5), 
                  (text_x + text_size[0], text_y + 5), (0, 0, 0), -1)
    cv2.putText(image, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 
                0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return image

def logging_csv(number, pre_processed_landmark_list):
    if 0 <= number <= 9:
        csv_path = 'model/keypoint_classifier/keypoint.csv'
        with open(csv_path, 'a', newline="") as f:
            writer = csv.writer(f)
            writer.writerow([number, *pre_processed_landmark_list])

def select_mode(key, mode):
    number = -1
    reset = False
    if 48 <= key <= 57:  # 0-9 keys
        number = key - 48
    if key == 107:  # 'k' for keypoint logging mode
        mode = 1
    if key == 110:  # 'n' for normal mode
        mode = 0
    if key == 114:  # 'r' to reset running total
        reset = True
    return number, mode, reset

def draw_mode_overlay(image, mode, number):
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.8
    thickness = 1
    white = (255, 255, 255)
    red = (0, 0, 255)
    if mode == 1:
        mode_text = "MODE: Logging Keypoints"
        cv2.putText(image, mode_text, (10, 30), font, font_scale - 0.1, white, thickness, cv2.LINE_AA)
        
        mode_num_text = ""
        if 0 <= number <= 9:
            mode_num_text = f"NUM: {number}"
        cv2.putText(image, mode_num_text, (10, 60), font, font_scale, white, thickness, cv2.LINE_AA)
        
    if not model_available and mode != 1:
        cv2.putText(image, "Model not available. Press 'k' to collect data.", 
                    (10, 30), font, font_scale - 0.2, red, thickness, cv2.LINE_AA)
    return image

def draw_info_panel(image, running_product, current_total, running_total, reset_triggered, reset_frame_count, current_left, current_right):
    panel_height = 180
    panel = np.zeros((panel_height, image.shape[1], 3), dtype=np.uint8)
    green = (0, 255, 0)
    yellow = (0, 255, 255)
    white = (255, 255, 255)
    red = (0, 0, 255)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    thickness = 1
    
    detected_text = f"Left: {current_left if current_left is not None else 'None'} | Right: {current_right if current_right is not None else 'None'}"
    cv2.putText(panel, detected_text, (10, 30), font, font_scale, green, thickness, cv2.LINE_AA)
    
    total_text = f"Current Total: {current_total}"
    cv2.putText(panel, total_text, (10, 60), font, font_scale, yellow, thickness, cv2.LINE_AA)
    
    running_total_text = f"Running Total (SUM): {running_total}"
    cv2.putText(panel, running_total_text, (10, 90), font, font_scale, white, thickness, cv2.LINE_AA)
    
    running_product_text = f"Running Total (PRODUCT): {running_product}"
    cv2.putText(panel, running_product_text, (10, 120), font, font_scale, white, thickness, cv2.LINE_AA)
    
    if reset_triggered and reset_frame_count < 30:
        cv2.putText(panel, "Running Total and Product Reset!", (10, 150), 
                    font, font_scale - 0.2, red, thickness, cv2.LINE_AA)
        reset_triggered = True
        reset_frame_count += 1
    else:
        reset_triggered = False
        reset_frame_count = 0
    combined = np.vstack((image, panel))
    return combined, reset_triggered, reset_frame_count

def mirror_landmarks(landmark_list):
    mirrored_list = []
    for i in range(0, len(landmark_list), 2):
        x = -landmark_list[i]
        y = landmark_list[i + 1]
        mirrored_list.extend([x, y])
    return mirrored_list

def classify_gesture(pre_processed_landmark_list):
    input_data = np.array(pre_processed_landmark_list, dtype=np.float32)
    input_data = input_data.reshape(-1, 21, 2, 1)  # Shape: (1, 21, 2, 1)
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])
    gesture_id = np.argmax(output[0])  # Get the class index for the first sample
    confidence = output[0][gesture_id]
    print(f"Confidence: {confidence}, Gesture ID: {gesture_id}")
    if confidence < detection_confidence:
        gesture_id = -1
    return gesture_id

def main():
    print("Welcome to Abacus Number Sign Recognition")
    print("Press 'k' to enter data collection mode, 'n' to exit to normal mode")
    print("In data collection mode, show a gesture and press a number key (0-9) to log it")
    print("Press 'r' to reset running total and product")
    print("Press ESC to exit")
    
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
    
    hands = mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=detection_confidence,
        min_tracking_confidence=0.5
    )
    
    mode = 0
    number = -1
    running_total = 0
    running_product = 1  # Initialize to 1 for multiplication
    current_total = 0
    prev_left = None
    prev_right = None
    reset_triggered = False
    reset_frame_count = 0
    gesture_stable_time = 0
    last_gesture_time = 0
    
    while cap.isOpened():
        ret, image = cap.read()
        if not ret:
            break
        
        key = cv2.waitKey(10)
        if key == 27:  # ESC to exit
            break
        number, mode, reset = select_mode(key, mode)
        
        image = cv2.flip(image, 1)
        debug_image = image.copy()
        debug_image = draw_mode_overlay(debug_image, mode, number)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = hands.process(image_rgb)
        image = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        
        # Initialize with previous values
        current_left = prev_left
        current_right = prev_right
        left_value = 0 if current_left is None or not isinstance(current_left, int) else current_left * 10
        right_value = 0 if current_right is None or not isinstance(current_right, int) else current_right
        
        print("--- New Frame ---")
        if results.multi_hand_landmarks:
            print(f"Hands detected: {len(results.multi_hand_landmarks)}")
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                hand_label = handedness.classification[0].label
                print(f"Processing {hand_label} hand")
                
                brect = calc_bounding_rect(debug_image, hand_landmarks)
                landmark_list = calc_landmark_list(debug_image, hand_landmarks)
                pre_processed_landmark_list = pre_process_landmark(landmark_list)
                
                if mode == 1 and 0 <= number <= 9:
                    logging_csv(number, pre_processed_landmark_list)
                
                if hand_label == 'Left':
                    pre_processed_landmark_list = mirror_landmarks(pre_processed_landmark_list)
                
                # Check if model is available
                if model_available:
                    gesture_id = classify_gesture(pre_processed_landmark_list)
                else:
                    gesture_id = -1
                
                if gesture_id != -1:
                    if hand_label == 'Left':
                        left_value = gesture_id * 10
                        current_left = left_value
                        print(f"Left hand detected: {gesture_id}, Value: {left_value}")
                    else:
                        right_value = gesture_id
                        current_right = gesture_id
                        print(f"Right hand detected: {gesture_id}, Value: {right_value}")
                else:
                    if hand_label == 'Left':
                        current_left = None
                        print("Left hand: No gesture detected")
                    else:
                        current_right = None
                        print("Right hand: No gesture detected")
                
                debug_image = draw_bounding_rect(debug_image, brect)
                debug_image = draw_info_text(debug_image, brect, hand_label, str(left_value if hand_label == 'Left' else right_value))
                if mode == 1:
                    mp_drawing.draw_landmarks(debug_image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        else:
            print("No hands detected")
            current_left = None
            current_right = None
        
        # Calculate current_total
        print(f"Final - Left: {current_left}, Right: {current_right}, Left Value: {left_value}, Right Value: {right_value}")
        current_total = left_value + right_value
        if current_total == 0:
            print("Current Total: 0 (No valid gestures)")
        else:
            print(f"Current Total: {current_total}")
        
        current_time = time.time()
        if reset or (isinstance(current_left, int) and isinstance(current_right, int) and current_left == 0 and current_right == 0):
            running_total = 0
            running_product = 1  # Reset to 1 for multiplication
            current_total = 0
            prev_left = None
            prev_right = None
            gesture_stable_time = 0
            last_gesture_time = 0
            reset_triggered = True
            reset_frame_count = 0
            print("Reset triggered")
        
        # Check stability for running total and product
        if current_left == prev_left and current_right == prev_right and current_total != 0:
            if gesture_stable_time == 0:
                gesture_stable_time = current_time
            elif current_time - gesture_stable_time >= STABILITY_CHECK_SECONDS:
                if current_time - last_gesture_time >= STABILITY_CHECK_SECONDS:
                    running_total += current_total
                    running_product *= current_total
                    last_gesture_time = current_time
                    gesture_stable_time = 0
        else:
            gesture_stable_time = 0
            print("Gesture changed, resetting stability timer")
        
        prev_left = current_left
        prev_right = current_right
        
        debug_image, reset_triggered, reset_frame_count = draw_info_panel(
            debug_image, running_product, current_total, running_total, reset_triggered, reset_frame_count, current_left, current_right
        )
        
        cv2.imshow('Abacus Number Sign Recognition', debug_image)
    
    cap.release()
    cv2.destroyAllWindows()
    hands.close()

if __name__ == "__main__":
    main()