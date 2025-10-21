#!/usr/bin/env python
# -*- coding: utf-8 -*-

import cv2
from djitellopy import Tello
from ultralytics import YOLO
import threading
import time
import copy
import base64
import json
import numpy as np
from dds_cloudapi_sdk import Config
from dds_cloudapi_sdk import Client
from dds_cloudapi_sdk.tasks.v2_task import V2Task
from vit_track import VitTrack
from gpt import vqa, task_planning

# DINO-X API Tokens
token_pools_used = [
    '2ea790b2d4a0798b696c7fb851640bdb',
    '1dd335327a9b74a20173120abd48304a',
    '18484bc8d68e36170f419ba4ee828002',
    'c2fc8378b3cc5d0e8d2accc5fe73ec69',
    '1cdfdedec1463e2e5763b441b6195f38',
    '05462ec0bf5c064a4a3d1e029cad9b82',
    'a43da2e175c898f55b045c1a0d59bb22'
]

token = "2ea790b2d4a0798b696c7fb851640bdb"
config = Config(token)

# OpenAI API Key
import os
os.environ["OPENAI_API_KEY"] = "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"

class AirStar:
    def __init__(self):
        self.tello = Tello()
        self.init_tello()
        self.h_fov = 66.08 # TODO: needs to verify
        
        self.det_model = YOLO("YOLOv10n_gestures.pt", verbose=False)
        self.tracker = VitTrack('object_tracking_vittrack_2023sep.onnx')
        
        self.target_area_ratio = 0.4
        self.max_speed = 30
        
        # --- 状态管理和线程控制 ---
        
        # self.running 用于控制监控线程 (battery, visual) 和主循环
        self.running = True 
        
        # self.task_abort_flag 用于通知 *当前任务* 停止
        self.task_abort_flag = threading.Event()
        
        # self.task_thread 将持有当前任务线程的引用
        self.task_thread = None
        
        # --- 结束 ---
        
        self.mode = "standby"
        self.box = None
        
        self.dino_client = Client(config)
        
        self.name_mapping = {
            "like": "Up",
            "dislike": "Down",
            "ok": "Quit",
        }

    def init_tello(self):
        self.tello.connect()
        self.tello.streamon()
        self.frame_read = self.tello.get_frame_read()
        if self.frame_read is None:
            print("错误：无法读取无人机视频流。请检查连接。")
            exit(-1)
        # 初始化 self.frame
        while self.frame_read.frame is None:
            print("等待第一帧...")
            time.sleep(0.1)
        self.frame = self.frame_read.frame

    def takeoff(self):
        self.tello.takeoff()

    def land(self):
        self.tello.land()
    
    def get_frame(self):
        frame = self.frame_read.frame
        # 增加一个检查，防止在刚启动时读到空帧
        if frame is None:
            print("Warning: get_frame() 读到空帧")
            return self.frame # 返回上一帧有效帧
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return frame

    def parse_gesture(self):
        frame = self.get_frame() # 使用 get_frame 保证是 RGB
        detections = self.det_model(frame)[0].boxes

        if detections is None or len(detections) == 0:
            return ""

        for box in detections:
            cls_id = int(box.cls[0])
            class_name = self.det_model.names[cls_id]
            confidence = box.conf[0]
            if class_name in ["like", "dislike", "ok"]:
                if confidence > 0.6:
                    print(
                        f"gesture detected: {class_name}, confidence: {confidence:.2f}"
                    )
                    return self.name_mapping[class_name]
        return ""

    
    def move_by_command(self, class_name):
        vx, vy, vz = 0.0, 0.0, 0.0
        if class_name == "Up":
            vz = self.max_speed
        elif class_name == "Down":
            vz = -self.max_speed
        elif class_name == "Quit":
            self.mode = "standby"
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
            "bbox_threshold": 0.5,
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
        if self.task_abort_flag.is_set(): return

        img_height, img_width = self.frame.shape[:2]
        bbox = np.array(init_det["bbox"]).reshape(2,2)
        box_center = (bbox[0,:] + bbox[1,:]) / 2
        horizontal_center = img_width / 2
        horizontal_offset = box_center[0] - horizontal_center
        print("horizontal offset:", horizontal_offset)

        angle_to_rotate = (horizontal_offset / img_width) * self.h_fov
        
        if self.task_abort_flag.is_set(): return
        
        if angle_to_rotate > 0:
            self.tello.rotate_clockwise(int(angle_to_rotate))
        else:
            self.tello.rotate_counter_clockwise(int(-angle_to_rotate))
        time.sleep(1)
        
        if self.task_abort_flag.is_set(): return
        
        if abs(horizontal_offset) > img_width * 0.2:
            print("Re-calibrating the bounding box after rotation")
            frame = self.get_frame()
            det_results = self.grounding_detection(self.language_description, frame)
            x1, y1, x2, y2 = det_results[0]['bbox']
            init_det['frame'] = frame
            init_det["bbox"] = np.array([x1, y1, x2, y2]).astype(np.int32).reshape(2, 2)


    def move_to_target(self, init_det: dict):
        img_height, img_width = self.frame.shape[:2]
        self.rotate_to_object(init_det)
        
        if self.task_abort_flag.is_set():
            print("Task aborted before moving to target.")
            self.tello.send_rc_control(0, 0, 0, 0)
            return

        bbox = np.array(init_det["bbox"]).astype(np.int32).reshape(2, 2)
        init_frame = init_det["frame"]        
        
        w_box = bbox[1,0] - bbox[0,0]
        h_box = bbox[1,1] - bbox[0,1]
        bbox = (bbox[0,0], bbox[0,1], w_box, h_box)
        self.tracker.init(init_frame, bbox)

        self.tello.send_rc_control(0, 30, 0, 0)
        
        while not self.task_abort_flag.is_set():
            frame = self.get_frame()
            success, (x, y, w, h), score = self.tracker.infer(frame)
            self.box = (x, y, x+w, y+h)
                        
            if not success:
                print("Lost the target!")
                break
            if w / img_width > 0.7:
                print(f"Reached the target with width ratio {w / img_width:.2f}")
                break
            if h / img_height > 0.7:
                print(f"Reached the target with height ratio {h / img_height:.2f}")
                break
            if  y + h >= img_height - 20:
                print("Too close to the border, stopping")
                break
            
            bbox = np.array((x, y, x+w, y+h)).reshape(2, 2)
            offset = self.check_offset(bbox, img_width)
            if abs(offset) > img_width * 0.1:
                print("Adjusting orientation to the target")
                self.tello.send_rc_control(0, 0, 0, 0)
                
                if self.task_abort_flag.is_set(): break
                self.rotate_to_object({"bbox": self.box})
                
                if self.task_abort_flag.is_set(): break
                self.tello.send_rc_control(0, 30, 0, 0)
                continue
                
            if abs(offset) > img_width * 0.2:
                print("Re-initializing tracker due to large offset")
                bbox = (init_det['bbox'][0], init_det['bbox'][1], init_det['bbox'][2]-init_det['bbox'][0], init_det['bbox'][3]-init_det['bbox'][1])
                self.tracker.init(init_det["frame"], init_det['bbox'])
                continue
                
        self.tello.send_rc_control(0, 0, 0, 0)
        self.box = None
        
        if self.task_abort_flag.is_set():
            print("Move to target ABORTED.")
            
        self.mode = "standby"


    def search_target(self, language_description: str, rot_interval=45):
        total_interval = 0
        self.language_description = language_description + '.'
        
        while self.running and total_interval < 360 and not self.task_abort_flag.is_set():
            frame = self.get_frame()
            try:
                det_results = self.grounding_detection(language_description, frame)
            except RuntimeError as e:
                if 'Quota' in str(e):
                    print("DINO-X Quota exceeded, exiting.")
                    # 这是一个严重错误，我们可能需要停止
                    self.interrupt_and_land() 
                    return False, None
            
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
                print(f"Target {language_description} found! Boxing box:", det_results["bbox"])
                self.box = det_results["bbox"]
                det_results['frame'] = frame
                
                return True, det_results
            
            if self.task_abort_flag.is_set(): break
            
            self.tello.rotate_clockwise(rot_interval)
            total_interval += rot_interval
            time.sleep(0.5)            

        if self.task_abort_flag.is_set():
            print("Search target ABORTED.")
            self.tello.send_rc_control(0, 0, 0, 0)

        return False, None
    
    #============================================
    #============= High level APIs ==============
    #============================================
    def task_sequence_execution_api(self, user_command, execution_history=[]):
        self.task_abort_flag.clear()
        
        try:
            response = task_planning(user_command, execution_history)
            print("Task Planning Response:", response)
            procedure = json.loads(response)
            
            for step in procedure["plan"]:
                if self.task_abort_flag.is_set():
                    print(f"Task sequence ABORTED before step: {step['api_name']}")
                    self.tello.send_rc_control(0, 0, 0, 0)
                    self.mode = "standby"
                    return 
                
                print("Executing step:", step)
                api_function = getattr(self, step["api_name"])
                parameters = step["parameters"]
                api_function(**parameters)
                time.sleep(2) # 每步间隔1秒，确保稳定

        except Exception as e:
            print(f"Error during task execution: {e}")
            self.tello.send_rc_control(0, 0, 0, 0)
        
        # 任务自然结束（未被中断）
        if not self.task_abort_flag.is_set():
            print("Task sequence finished.")
            self.mode = "standby"


    def vqa_api(self, question="describe the image"):
        answer = vqa(question, self.frame)
        return answer

    def gesture_recognition_api(self):
       self.mode = "gesture"
       class_name = self.parse_gesture()
       
       while class_name != "Quit" and not self.task_abort_flag.is_set():
            vx, vy, vz = self.move_by_command(class_name)
            self.tello.send_rc_control(int(vx), int(vy), int(vz), 0)
            class_name = self.parse_gesture()
            time.sleep(0.2)

       if self.task_abort_flag.is_set():
           print("Gesture recognition ABORTED.")
       
       self.tello.send_rc_control(0, 0, 0, 0)
       self.mode = "standby"

       
    def nearby_searching_api(self, object_name_with_attributes):
        self.mode = "searching"
        print(self.tello.get_distance_tof())
        
        if self.task_abort_flag.is_set(): return
        
        if self.tello.get_distance_tof() > 20:
            self.tello.move_down(self.tello.get_distance_tof() - 20)
        
        if self.task_abort_flag.is_set(): return
        
        success, det_result = self.search_target(object_name_with_attributes)
        
        if self.task_abort_flag.is_set(): return
        
        if success:
            print("begin to navigate to target")
            self.move_to_target(det_result)
    
    def takeoff_api(self):
        self.takeoff()
    
    def landing_api(self):
        """
        这个 landing_api 是给 *任务计划* 使用的。
        它只负责降落，*不* 负责停止程序。
        """
        self.land()

    # --- (新功能) 用于发起新任务 ---
    def start_new_task(self, instruction, history=[]):
        if self.task_thread and self.task_thread.is_alive():
            print("Interrupting current task...")
            self.task_abort_flag.set()
            
            self.task_thread.join(timeout=2.0) 
            if self.task_thread.is_alive():
                print("Warning: Task thread did not terminate gracefully.")
            
            self.tello.send_rc_control(0, 0, 0, 0)
            print("Drone is hovering, ready for new task.")
            time.sleep(1) 

        print(f"Starting new task: {instruction}")
        self.task_thread = threading.Thread(
            target=self.task_sequence_execution_api, 
            args=(instruction, history)
        )
        self.task_thread.start()

    # --- (新功能) 用于侵入式降落和关闭 ---
    def interrupt_and_land(self):
        print("Shutdown command received...")
        # 1. 停止监控线程和主循环
        self.running = False
        
        # 2. 中断当前任务线程（如果存在）
        if self.task_thread and self.task_thread.is_alive():
            print("Interrupting task to land...")
            self.task_abort_flag.set()
            self.task_thread.join(timeout=2.0)

        # 3. 降落
        print("Landing drone...")
        try:
            self.tello.send_rc_control(0, 0, 0, 0) 
            self.tello.land()
            self.tello.streamoff()
        except Exception as e:
            print(f"Error during landing: {e}. Attempting emergency stop.")
            try:
                self.tello.emergency() 
            except:
                pass 
        
        print("Landed and stream off.")

    #============================================
    #========= Monitor and Listeners ============
    #============================================
    def battery_monitor(self):
        while self.running: 
            try:
                battery = self.tello.get_battery()
                print(f"Battery: {battery}%")
            except Exception as e:
                print(f"Battery monitor error: {e}")
            
            for _ in range(10):
                if not self.running: break
                time.sleep(1)
        print("Battery monitor stopped.")

    def visual_monitor(self):
        while self.running: 
            try:
                if self.frame_read is not None:
                    frame = self.frame_read.frame
                    if frame is None:
                        time.sleep(0.01)
                        continue
                    
                    # self.frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    self.frame = frame
                    
                    if self.box is not None:
                        try:
                            x1, y1, x2, y2 = map(int, self.box)
                            cv2.rectangle(self.frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        except Exception as e:
                            print(f"Error drawing box: {e}, box data: {self.box}")
                            self.box = None
            except Exception as e:
                print(f"Visual monitor error: {e}")
            
            time.sleep(0.03) # 约 30fps
        print("Visual monitor stopped.")

    
    # --- (关键修改) run 方法 - 增加了状态机提示 ---
    def run(self, instruction):
        
        battery_thread = threading.Thread(target=self.battery_monitor)
        monitor_thread = threading.Thread(target=self.visual_monitor)
        
        monitor_thread.start()
        battery_thread.start() 
        
        # 启动第一个任务
        if instruction:
            self.start_new_task(instruction, [])
            system_state = "BUSY" # 初始状态为忙碌
        else:
            system_state = "IDLE" # 没有初始指令，则为空闲
        
        print("\n" + "="*40)
        print("      AIR-STAR CONTROL INTERFACE      ")
        print("="*40)
        print("  [t] : Enter new task in console")
        print("  [l] : Force land and shutdown")
        print("  [ESC] : Force land and shutdown")
        print("="*40 + "\n")

        try:
            while self.running:
                if self.frame is None:
                    print("Waiting for frame...")
                    time.sleep(0.1)
                    continue
                
                # --- (新功能) 状态检测和提示 ---
                if system_state == "BUSY":
                    # 检查任务线程是否存活
                    if not (self.task_thread and self.task_thread.is_alive()):
                        print("\n" + "*"*30)
                        print("任务已完成。无人机待命中。")
                        print("Press [t] for new task, [l] or [ESC] to land and quit.")
                        print("*"*30 + "\n")
                        system_state = "IDLE"
                # --- 结束 ---
                
                display_frame = cv2.cvtColor(self.frame, cv2.COLOR_RGB2BGR)
                cv2.imshow("Tello Stream", display_frame)
                
                key = cv2.waitKey(30) & 0xFF
                if key != 255:
                    print(key)

                if key == 27 or key == ord('l'):
                    print("Shutdown key pressed. Initiating shutdown...")
                    self.running = False
                    break

                elif key == ord('t'):
                    if system_state == "BUSY":
                        print("\n>>> Task is running. Will interrupt and start new one.")
                    else:
                        print("\n>>> Drone is IDLE. Ready for new task.")
                        
                    try:
                        new_instruction = input(">>> Enter new instruction: ")
                        if new_instruction:
                            self.start_new_task(new_instruction, [])
                            system_state = "BUSY" # 切换到忙碌状态
                        else:
                            print("No instruction given, resuming.")
                    except Exception as e:
                        print(f"Error reading input: {e}")

        except KeyboardInterrupt:
            print("KeyboardInterrupt detected. Initiating shutdown...")
            self.running = False
        
        finally:
            self.interrupt_and_land()
            
            print("Waiting for monitor threads to join...")
            if monitor_thread.is_alive():
                monitor_thread.join()
            if battery_thread.is_alive():
                battery_thread.join()
            
            cv2.destroyAllWindows()
            print("Shutdown complete. Exiting.")


if __name__ == "__main__":
    airstar = AirStar()
    initial_cmd = "Recognize hand gestures to control the drone's height, fly to the white pot with plant in it, deescribe it, and then land beside it."
    # initial_cmd = "Fly to the can and land beside it."
    airstar.run(initial_cmd)