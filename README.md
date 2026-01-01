\# Vehicle Detection using YOLOv8



This project demonstrates an end-to-end Computer Vision pipeline for real-time vehicle detection using YOLOv8.

It focuses on perception logic commonly used in traffic monitoring and intelligent transportation systems.



\## Pipeline Overview

1\. Video input capture

2\. Frame-wise processing

3\. YOLOv8-based object detection

4\. Vehicle class filtering (car, bus, truck, motorcycle)

5\. Bounding box visualization

6\. Vehicle count display

7\. Output video generation



\## Technologies Used

\- Python

\- YOLOv8 (Ultralytics)

\- OpenCV



\## Project Structure

vehicle-detection-yolov8/

├── detect.py

├── requirements.txt

└── sample\_input/

&nbsp;   └── traffic.mp4



\## How to Run

1\. Install dependencies:

&nbsp;  pip install -r requirements.txt



2\. Run the detection script:

&nbsp;  python detect.py





\## Output

The script generates an output video with detected vehicles, bounding boxes, and the total vehicle count displayed per frame.

The output is generated locally during execution.



\## Notes

\- This repository focuses on demonstrating the core Computer Vision pipeline and detection logic.

\- The same pipeline can be adapted for edge devices such as NVIDIA Jetson platforms with appropriate optimization.



