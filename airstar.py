from calendar import c
import cv2
from djitellopy import Tello
from ultralytics import YOLO
import threading
import time
import copy
import base64
import cv2
import json
import numpy as np
from dds_cloudapi_sdk import Config
from dds_cloudapi_sdk import Client
from dds_cloudapi_sdk.tasks.v2_task import V2Task
from vit_track import VitTrack
from gpt import vqa, task_planning

token_pools_used = [
    "e623f88671b2bd0a6702966b1acfd57c",
]

token = "92a3c1740f21c47228d63a6a55c26029"
config = Config(token)

import os
os.environ["OPENAI_API_KEY"] = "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"

class AirStar:
    def __init__(self):
        self.tello = Tello()
        self.init_tello()
        self.h_fov = 66.08 # TODO: needs to verify
        
        self.det_model = YOLO("YOLOv10n_gestures.pt")
        self.tracker = VitTrack('object_tracking_vittrack_2023sep.onnx')
        
        self.target_area_ratio = 0.4
        self.max_speed = 30
        self.running = True
        self.mode = "standby"
        self.box = None
        
        self.dino_client = Client(config)
        
        self.name_mapping = {
            "like": "Up",
            "dislike": "Down",
            "stop": "Stop",
            "grabbing": "Backward",
            "fist": "Backward",
            "point": "Forward",
            "xsign": "Forward",
            "one": "Right",
            "peace": "Left",
            "peace_inverted": "Left",
            "take_picture": "Take Picture",
        }

    def init_tello(self):
        self.tello.connect()
        self.tello.streamon()
        self.frame_read = self.tello.get_frame_read()
        self.frame = self.frame_read.frame
        # self.img_height, self.img_width = self.frame.shape[:2]

    def takeoff(self):
        self.tello.takeoff()

    def land(self):
        self.tello.land()
    
    def get_frame(self):
        frame = self.frame_read.frame
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        return frame

    def parse_gesture(self):
        self.tello.streamon()
        frame = self.frame_read.frame
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        detections = self.det_model(frame)[0].boxes

        if detections is None or len(detections) == 0:
            print("No gesture detected")
            return None

        for box in detections:
            cls_id = int(box.cls[0])
            class_name = self.det_model.names[cls_id]
            confidence = box.conf[0]
            if class_name in [
                "like",
                "dislike",
                "xsign",
                "stop",
                "grabbing",
                "point",
                "one",
                "peace",
                "fist",
                "peace_inverted",
                "take_picture",
            ]:
                if confidence > 0.4:
                    print(
                        f"gesture detected: {class_name}, confidence: {confidence:.2f}"
                    )
                    return self.name_mapping[class_name]

        return None

    def move_by_command(self, class_name):
        vx, vy, vz = 0.0, 0.0, 0.0
        if class_name == "Up":
            vz = self.max_speed
        elif class_name == "Down":
            vz = -self.max_speed
        elif class_name == "Stop":
            vz = 0.0
            print("Hovering")
        elif class_name == "Left":
            vx = -self.max_speed
        elif class_name == "Right":
            vx = self.max_speed
        elif class_name == "Backward":
            vy = self.max_speed
        elif class_name == "Forward":
            vy = -self.max_speed
        elif class_name == "Take Picture":
            class_name = ""
            cv2.imwrite("picture.png", self.frame_read.frame)
            print("Picture taken")
        else:
            print("No valid gesture detected")

        return vx, vy, vz

    def grounding_detection(self, object_name_with_attributes, frame):
        api_path = "/v2/task/dinox/detection"
        api_body = {
            "model": "DINO-X-1.0",
            "prompt": {
                "type":"text",
                "text":object_name_with_attributes
            },
            "targets": ["bbox"],
            "bbox_threshold": 0.3,
            "iou_threshold": 0.8
        }
        _, buffer = cv2.imencode('.jpg', copy.deepcopy(frame))
        jpg_as_text = base64.b64encode(buffer).decode('utf-8')
        api_body["image"] = f"data:image/jpeg;base64,{jpg_as_text}"
        task = V2Task(api_path=api_path, api_body=api_body)
        self.dino_client.run_task(task)
        return task.result.get("objects", None)
    
        
    def check_offset(self, bbox, img_width):
        box_center = (bbox[0,:] + bbox[1,:]) / 2
        horizontal_center = img_width / 2
        horizontal_offset = box_center[0] - horizontal_center
        return horizontal_offset
    
    
    def rotate_to_object(self, init_det):
        img_height, img_width = self.frame.shape[:2]
        bbox = np.array(init_det["bbox"]).reshape(2,2)
        box_center = (bbox[0,:] + bbox[1,:]) / 2
        horizontal_center = img_width / 2
        horizontal_offset = box_center[0] - horizontal_center
        print("horizontal offset:", horizontal_offset)
        print("image width:", img_width)
        print("image height:", img_height)
        print("box center:", box_center)
        print("h_fov:", self.h_fov)

        angle_to_rotate = (horizontal_offset / img_width) * self.h_fov
        if angle_to_rotate > 0:
            self.tello.rotate_clockwise(int(angle_to_rotate))
        else:
            self.tello.rotate_counter_clockwise(int(-angle_to_rotate))
        time.sleep(1)
        
        if abs(horizontal_offset) > img_width * 0.2:
            print("Re-calibrating the bounding box after rotation")
            frame = self.get_frame()
            det_results = self.grounding_detection(self.language_description, frame)
            x1, y1, x2, y2 = det_results[0]['bbox']
            init_det['frame'] = frame
            init_det["bbox"] = np.array([x1, y1, x2, y2]).astype(np.int32).reshape(2, 2)


    def move_to_target(self, init_det: dict):
        # first rotate to face the target
        img_height, img_width = self.frame.shape[:2]
        self.rotate_to_object(init_det)
        
        # init Tracking model
        bbox = np.array(init_det["bbox"]).astype(np.int32).reshape(2, 2)
        init_frame = init_det["frame"]
        
        # draw initial bbox
        c1 = (bbox[0,0], bbox[0,1])
        c2 = (bbox[1,0], bbox[1,1])
        cv2.rectangle(init_frame, c1, c2, (0,255,0), 2)
        cv2.imwrite("init_box.png", init_frame)
        
        
        w_box = bbox[1,0] - bbox[0,0]
        h_box = bbox[1,1] - bbox[0,1]
        bbox = (bbox[0,0], bbox[0,1], w_box, h_box)  # x, y, w, h
        self.tracker.init(init_frame, bbox)

        # self.tello.send_rc_control(0, 10, 0, 0)
        while self.running:
            frame = self.get_frame()
            success, (x, y, w, h), score = self.tracker.infer(frame)
            self.box = (x, y, x+w, y+h)
                        
            # print(self.box)
            if not success:
                print("Lost the target!")
                break
            if w / img_width > 0.7:
                print(f"Reached the target with width ratio {w / img_width:.2f}")
                break
            if h / img_height > 0.7:
                print(f"Reached the target with height ratio {h / img_height:.2f}")
                break
            if y <= 20 or x <= 20 or x + w >= img_width - 20 or y + h >= img_height - 20:
                print("Too close to the border, stopping")
                break
            
            bbox = np.array((x, y, x+w, y+h)).reshape(2, 2)
            offset = self.check_offset(bbox, img_width)
            if abs(offset) > img_width * 0.1:
                print("Adjusting orientation to the target")
                self.rotate_to_object({"bbox": self.box})
                continue
                
            if abs(offset) > img_width * 0.2:
                # reinit tracker
                print("Re-initializing tracker due to large offset")
                bbox = (init_det['bbox'][0], init_det['bbox'][1], init_det['bbox'][2]-init_det['bbox'][0], init_det['bbox'][3]-init_det['bbox'][1])
                self.tracker.init(init_det["frame"], init_det['bbox'])
                continue
                
            self.tello.move_forward(20)
        
        self.mode = "standby"


    def search_target(self, language_description: str, rot_interval=45):
        total_interval = 0
        self.language_description = language_description
        while self.running and total_interval < 360:
            frame = self.get_frame()
            det_results = self.grounding_detection(language_description, frame)
            
            if det_results is None or len(det_results) == 0:
                print("Target not found, rotating...")
                self.box = None
            else:
                x1, y1, x2, y2 = det_results[0]['bbox']
                x1 = int(x1)
                y1 = int(y1)
                x2 = int(x2)
                y2 = int(y2)
                if x2 - x1 < 20 or y2 - y1 < 20:
                    print("Target Too Small!")
                    continue
                det_results = {"bbox": [x1, y1, x2, y2]}
                print("Target found! Boxing box:", det_results["bbox"])
                self.box = det_results["bbox"]
                det_results['frame'] = frame
                
                return True, det_results
            
            self.tello.rotate_clockwise(rot_interval)
            total_interval += rot_interval
            time.sleep(0.5)            

        return False, None
    

    
    #============================================
    #============= High level APIs ==============
    #============================================
    def task_sequence_execution_api(self, user_command, execution_history=[]):
        response = task_planning(user_command, execution_history)
        procedure = json.loads(response)
        for step in procedure["plan"]:
            api_function = getattr(self, step["api_name"])
            parameters = step["parameters"]
            api_function(**parameters)

    def vqa_api(self, question="describe the image"):
        cv2.imwrite("vqa_input.png", self.frame)
        answer = vqa(question, self.frame) # TODO history
        cv2.imwrite("vqa_input2.png", self.frame)
        return answer

    def gesture_recognition_api(self):
       self.mode = "gesture"
       print("Switched to gesture recognition mode")
    
    def nearby_searching_api(self, language_description):
        self.mode = "searching"
        success, det_result = self.search_target(language_description)
        if success:
            print("begin to navigate to target")
            self.move_to_target(det_result)

    #============================================
    #========= Monitor and Listeners ============
    #============================================
    def battery_monitor(self):
        while self.running:
            battery = self.tello.get_battery()
            print(f"Battery: {battery}%")
            time.sleep(10)

    def visual_monitor(self):
        while self.running:
            if self.frame_read is not None:
                frame = self.frame_read.frame
                self.frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if self.box is not None:
                    x1, y1, x2, y2 = self.box
                    cv2.rectangle(self.frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    def gesture_listener(self):
        while self.running:
            if not self.mode == "gesture":
                time.sleep(1)
                continue
            class_name = self.parse_gesture()
            if class_name:
                vx, vy, vz = self.move_by_command(class_name)
                self.tello.send_rc_control(int(vx), int(vy), int(vz), 0)
                time.sleep(1)
                self.tello.send_rc_control(0, 0, 0, 0)
                self.mode = "standby"
                print("Switched back to standby mode")
            time.sleep(0.1)


    def run(self):
        # self.takeoff()
        # self.tello.move_down(50)
        # llm_listener_thread = threading.Thread(target=self.llm_listener)
        battery_thread = threading.Thread(target=self.battery_monitor)
        monitor_thread = threading.Thread(target=self.visual_monitor)
        vqa_thread = threading.Thread(target=self.vqa_api, args=("describe the image",))
        # search_thread = threading.Thread(target=self.short_navigation_api, args=('bottle.',))
        # llm_listener_thread.start()
        monitor_thread.start()
        battery_thread.start() 
        vqa_thread.start()
        # search_thread.start()
        # self.search_target('bottle.')
        # gesture_thread = threading.Thread(target=self.gesture_listener)
        # gesture_thread.start()
        
        try:
            while True:
                cv2.imshow("Tello Stream", self.frame)
                key = cv2.waitKey(30) & 0xFF
                if key == 27:
                    print("exit!")
                    break
                # time.sleep(1)
        except KeyboardInterrupt:
            self.running = False
            self.land()
            self.tello.streamoff()
            print("Landed and stream off")


if __name__ == "__main__":
    airstar = AirStar()
    airstar.run()
    # airstar.tello.takeoff()
    # airstar.search_target('bottle.')
