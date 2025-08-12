import cv2
import torch
from ultralytics import YOLO
import numpy as np
import time
import pygame
import threading

class LiveObjectDetectorWithSound:
    def __init__(self, model_path='yolov5s.pt', monitored_object='bottle', alarm_duration=3, cooldown=5):
        self.model = YOLO(model_path)
        self.cap = cv2.VideoCapture(0)
        self.colors = np.random.randint(0, 255, (80, 3), dtype=np.uint8)
        self.monitored_object = monitored_object.lower()
        self.alarm_playing = False
        self.alarm_duration = alarm_duration  # seconds
        self.cooldown = cooldown  # seconds
        self.last_alarm_time = 0
        
        # Initialize sound mixer and load alarm
        pygame.mixer.init()
        self.alarm_sound = pygame.mixer.Sound("alarm.mp3")  # alarm sound file path here
        
    def _play_alarm_sound(self):
        self.alarm_sound.play()
        time.sleep(self.alarm_duration)
        self.alarm_sound.stop()
        self.alarm_playing = False
        self.last_alarm_time = time.time()
    
    def start_detection(self):
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            start = time.time()
            results = self.model(frame)
            object_found = False

            for res in results:
                boxes = res.boxes.cpu().numpy()
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].astype(int)
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    label = f"{res.names[cls_id]} {conf:.2f}"
                    color = [int(c) for c in self.colors[cls_id]]

                    # Draw bounding box and label
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

                    # Check for monitored object
                    if res.names[cls_id].lower() == self.monitored_object:
                        object_found = True
                        # Highlight with a distinct color
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 4)  # Orange box

            # Alarm logic with cooldown
            current_time = time.time()
            if object_found and not self.alarm_playing and (current_time - self.last_alarm_time > self.cooldown):
                self.alarm_playing = True
                threading.Thread(target=self._play_alarm_sound).start()
                cv2.putText(frame, f"ALERT: {self.monitored_object.upper()} DETECTED!", (40, 60), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

            # Show FPS
            fps = 1 / (time.time() - start)
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (50, 205, 50), 2)  # Lime green

            cv2.imshow("Live Object Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        self.cap.release()
        cv2.destroyAllWindows()

# Example usage
if __name__ == "__main__":
    detector = LiveObjectDetectorWithSound(monitored_object='bottle', alarm_duration=3, cooldown=5)
    detector.start_detection()
