import os
# CRITICAL: Lock MediaPipe to pure software execution BEFORE importing libraries
os.environ["MEDIAPIPE_DISABLE_GPU"] = "1"

import cv2
import numpy as np
import mediapipe as mp
import sys

# 1. Configure the official MediaPipe Object Detector Task API
BaseOptions = mp.tasks.BaseOptions
ObjectDetector = mp.tasks.vision.ObjectDetector
ObjectDetectorOptions = mp.tasks.vision.ObjectDetectorOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = ObjectDetectorOptions(
    base_options=BaseOptions(
        model_asset_path='phone_detector.tflite',
        delegate=mp.tasks.BaseOptions.Delegate.CPU # Bind tracking directly to CPU threads
    ),
    max_results=3,
    score_threshold=0.20, # Capture any solid matches above 20%
    running_mode=VisionRunningMode.IMAGE
)

print("--- Running CPU-Shielded MediaPipe Decoder ---")
try:
    image_path = 'captured_image.jpg'
    cv_image = cv2.imread(image_path)

    if cv_image is None:
        print(f"[ERROR] Could not find {image_path}")
        sys.exit(1)

    # Standardize image memory structure
    rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
    rgb_image = np.ascontiguousarray(rgb_image)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)

    # 2. Execute inference and let MediaPipe decode its own anchor layers
    with ObjectDetector.create_from_options(options) as detector:
        detection_result = detector.detect(mp_image)

    print("\n=== LOCAL DETECTION RESULTS ===")
    if not detection_result.detections:
        print("[-] No phones detected. Try shifting your lighting or angling the device closer.")
    else:
        print(f"[SUCCESS] Found {len(detection_result.detections)} target bounding matrix matches!")
        for i, detection in enumerate(detection_result.detections):
            category = detection.categories[0]
            confidence = round(category.score * 100, 1)
            bbox = detection.bounding_box

            x, y, w, h = bbox.origin_x, bbox.origin_y, bbox.width, bbox.height
            print(f"[MATCH {i+1}] Label: {category.category_name} | Confidence: {confidence}%")

            # Draw boundaries directly onto pixel dimensions
            cv2.rectangle(cv_image, (x, y), (x + w, y + h), (0, 255, 0), 3)
            label = f"Phone: {confidence}%"
            cv2.putText(cv_image, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        output_path = 'detected_phone.jpg'
        cv2.imwrite(output_path, cv_image)
        print(f"\n[SAVED] Processed image successfully written to '{output_path}'")

except Exception as e:
    print(f"[FAILED] Inference run broken: {e}")
