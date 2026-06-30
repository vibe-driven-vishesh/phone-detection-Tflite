=> phone-detection-Tflite

An end-to-end computer vision pipeline featuring a mobile-optimized object detection model. This project spans custom dataset collection via webcam, cloud-based training, and a local, CPU-isolated deployment inside an Ubuntu VirtualBox virtual machine using Google's modernized LiteRT framework.


# Key Features

Headless VM Workaround: Bypasses VirtualBox simulated 3D graphics layer/GPU configuration crashes by forcing pure, software-isolated CPU matrix calculations (`DISPLAY=`).

Authentic Dataset: Built using a custom-made library of webcam frames captured under varying real-world household lighting, angles, and hand placements.

Modern Edge Stack: Integrated with Google’s newly updated **LiteRT** (`ai-edge-litert`) and **MediaPipe Object Detector API** to decode raw output tensors across 12,276 dynamic anchor box regions down to absolute pixel boundaries.


=> Repository Structure

├── Track2_Data_Collection.ipynb  # Interactive webcam collection & 80/20 data split
├── stable_test.py                # Isolated CPU execution inference script
├── phone_detector.tflite         # Trained edge-optimized model binaries
└── custom_images/                # Core dataset engine 
    ├── labelmap.pbtxt            # Protocol Buffer mapping for class IDs
    ├── train/                    # Shuffled image/XML pairs for training
    └── test/                     # Validation image/XML pairs for testing

=> Setup & Installation

Before launching the pipeline, configure your local environment and install the required machine learning dependencies:
pip install ai-edge-litert mediapipe opencv-python numpy matplotlib

=> How to Run
1. Data Collection & Partitioning
Open Track2_Data_Collection.ipynb in Jupyter. Run the interactive stream cell:

Position your target object in front of the lens.

Press s to snap a high-quality cropped frame into the asset pool.

Press q to close the live camera stream.

Execute the partitioning cells to automatically shuffle and distribute your assets into a distinct 80/20 train/test split.

2. Running Model Inference
To bypass virtual display driver loops and execute the optimized .tflite model directly on the hardware threads of the CPU, run the shielded script command inside your Ubuntu terminal:
DISPLAY= python stable_test.py


=> Project Observations & Insights
Cloud to Edge: The core model was trained over 30 epochs on Google Colab using a lightweight architecture before being compiled down into an edge-friendly, low-latency .tflite binary.

Authentic Learning Curves: 
Because the initial asset library was lean, the early prototype exhibits transparent, real-world "rookie AI" traits—such as mistaking a matte-black charging adapter for a smartphone at ~42% confidence. This forms an honest baseline for ongoing dataset expansion and retraining phases.
