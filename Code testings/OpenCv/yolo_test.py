import cv2
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO(r"D:\downloads\best_ncnn_model", task="detect")

    results = model.predict(
        source=r"D:\downloads\Gate detection.v1i.yolov8\valid\images\file_947_jpg.rf.a10662f620137ac09ccde59d93b5f87a.jpg",
        conf=0.35
    )

    # Render the bounding boxes directly onto the image array (BGR format)
    annotated_frame = results[0].plot()

    # Show using standard OpenCV window
    cv2.imshow("NCNN Bounding Box Prediction", annotated_frame)
    cv2.waitKey(0)  # Press any key to close the window
    cv2.destroyAllWindows()