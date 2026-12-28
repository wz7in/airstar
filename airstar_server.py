#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import cv2
from djitellopy import Tello
from ultralytics import YOLO
import threading
import time
import copy
import base64
import json
from contextlib import contextmanager
import numpy as np
from dds_cloudapi_sdk import Config
from dds_cloudapi_sdk import Client
from dds_cloudapi_sdk.tasks.v2_task import V2Task
from gpt import vqa, task_planning
from prompt import history_chat_prompt

# 新增导入
import asyncio
import queue

# DINO-X API token is configured through the environment.

config = Config(os.environ.get("DINO_API_TOKEN", ""))


class AirStar:
    def __init__(self, loop, status_queue, video_queue):
        self.tello = Tello()
        self.init_tello()
        self.h_fov = 66.08 # TODO: needs to verify
        
        self.det_model = YOLO("YOLOv10n_gestures.pt", verbose=False)
        
        self.target_area_ratio = 0.4
        self.max_speed = 30
        
        # --- 状态管理和线程控制 ---
        self.running = True 
        self.task_abort_flag = threading.Event()
        self.task_thread = None
        
        # --- 与 FastAPI/Asyncio 通信 ---
        self.loop = loop # asyncio 事件循环
        self.status_queue = status_queue # 用于发送状态、vqa、电池信息 (asyncio.Queue)
        self.video_queue = video_queue   # 仅用于发送视频帧 (queue.Queue)
        # ---
        
        self.vqa_question_event = threading.Event()
        self.vqa_received_question = None
        
        self.mode = "standby"
        self.state = "land"
        self.box = None
        self.conversation_history = []
        self.task_history = []
        self.execute_history = []
        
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
        # 初始化 self.frame (BGR 格式)
        while self.frame_read.frame is None:
            print("等待第一帧...")
            time.sleep(0.1)
        # DJITelloPy decodes PyAV frames as RGB. OpenCV and Ultralytics use BGR.
        self.frame = cv2.cvtColor(self.frame_read.frame, cv2.COLOR_RGB2BGR)

    
    def takeoff(self):
        self.tello.takeoff()

    
    def land(self):
        self.tello.land()
    
    
    def get_frame(self):
        """
        从 self.frame (由 visual_monitor 线程更新) 
        获取一个新的 BGR 副本，供模型和 JPEG 编码使用。
        """
        if self.frame is None:
            print("Warning: get_frame() 读到空帧")
            # 返回一个黑色图像以防止崩溃
            return np.zeros((720, 960, 3), dtype=np.uint8)
        
        return self.frame.copy()

    
    def parse_gesture(self):
        frame = self.get_frame()
        detections = self.det_model(frame)[0].boxes

        if detections is None or len(detections) == 0:
            return ""

        for box in detections:
            cls_id = int(box.cls[0])
            class_name = self.det_model.names[cls_id]
            confidence = box.conf[0]
            if class_name in ["like", "dislike", "ok"]:
                if confidence > 0.6:
                    self.send_status({"type": "log", 
                                      "payload": f"Gesture detected: {class_name}, conf: {confidence:.2f}"})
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
        api_path = "/v2/task/dinox/detection" # /v2/task/grounding_dino/detection
        api_body = {
            "model": "DINO-X-1.0", # GroundingDino-1.5-Pro
            "prompt": {
                "type":"text",
                "text":object_name_with_attributes
            },
            "targets": ["bbox"],
            "bbox_threshold": 0.4,
            "iou_threshold": 0.8
        }
        # frame 已经是 BGR 格式
        _, buffer = cv2.imencode('.jpg', copy.deepcopy(frame))
        jpg_as_text = base64.b64encode(buffer).decode('utf-8')
        api_body["image"] = f"data:image/jpeg;base64,{jpg_as_text}"
        task = V2Task(api_path=api_path, api_body=api_body)
        with self.hover_during_cloud_request():
            self.dino_client.run_task(task)
        return task.result.get("objects", None)
    
    
    def rotate_to_object(self, init_det):
        if self.task_abort_flag.is_set(): return

        img_height, img_width = self.frame.shape[:2]
        bbox = np.array(init_det["bbox"]).reshape(2,2)
        box_center = (bbox[0,:] + bbox[1,:]) / 2
        horizontal_center = img_width / 2
        horizontal_offset = box_center[0] - horizontal_center
        self.send_status({"type": "log", "payload": f"Horizontal offset: {horizontal_offset:.2f}"})

        angle_to_rotate = int((horizontal_offset / img_width) * self.h_fov)
        
        if self.task_abort_flag.is_set() or angle_to_rotate == 0: return
        
        if angle_to_rotate > 0:
            self.send_status({"type": "log", "payload": f"Rotating clockwise {angle_to_rotate} deg"})
            self.tello.rotate_clockwise(angle_to_rotate)
        else:
            self.send_status({"type": "log", "payload": f"Rotating counter-clockwise {-angle_to_rotate} deg"})
            self.tello.rotate_counter_clockwise(-angle_to_rotate)
        time.sleep(1)
        
        if self.task_abort_flag.is_set(): return
        
        if abs(horizontal_offset) > img_width * 0.2:
            self.send_status({"type": "log", "payload": "Re-calibrating box after rotation"})
            frame = self.get_frame()
            det_results = self.grounding_detection(self.language_description, frame)
            x1, y1, x2, y2 = det_results[0]['bbox']
            init_det['frame'] = frame
            init_det["bbox"] = np.array([x1, y1, x2, y2]).astype(np.int32).reshape(2, 2)


    def move_to_target(self, init_det: dict):
        try:
            self.rotate_to_object(init_det)
            if self.task_abort_flag.is_set():
                self.send_status({"type": "log", "payload": "Task aborted before moving."})
                return

            img_height, img_width = self.frame.shape[:2]
            x1, y1, x2, y2 = np.asarray(init_det["bbox"]).reshape(4)
            if (x2 - x1 > img_width * 0.7 or y2 - y1 > img_height * 0.7
                    or y2 >= img_height - 20):
                self.send_status({"type": "log", "payload": "Target box is too large or near the bottom edge. Forward move skipped."})
                return

            self.send_status({"type": "log", "payload": "Moving forward 100 cm."})
            if self.task_abort_flag.is_set():
                return

            # A lost reply can follow a completed move. Send the displacement only once.
            response = self.tello.send_command_with_return("forward 100")
            if self.task_abort_flag.is_set():
                return
            if response.strip().lower() != "ok":
                raise RuntimeError(f"forward 100 failed: {response}")
            self.send_status({"type": "log", "payload": "Tello confirmed the 100 cm forward move."})
        finally:
            self.box = None
            self.mode = "standby"


    def search_target(self, language_description: str, rot_interval=45):
        total_interval = 0
        self.language_description = language_description + '.'
        
        while self.running and total_interval < 360 and not self.task_abort_flag.is_set():
            frame_bgr = self.frame # 使用 BGR 干净帧
            try:
                det_results = self.grounding_detection(language_description, frame_bgr)
            except RuntimeError as e:
                if 'Quota' in str(e):
                    message = f"DINO-X detection failed: {e}. Stopping task and landing."
                    print(message, flush=True)
                    self.send_status({"type": "log", "payload": message})
                    self.interrupt_and_land() 
                    return False, None
                raise

            print(f"DINO-X search at {total_interval} deg: {len(det_results or [])} detections", flush=True)
            
            if det_results is None or len(det_results) == 0:
                self.send_status({"type": "log", "payload": "Target not found, rotating..."})
                self.box = None
            else:
                x1, y1, x2, y2 = det_results[0]['bbox']
                x1 = int(x1); y1 = int(y1); x2 = int(x2); y2 = int(y2)
                
                if x2 - x1 < 20 or y2 - y1 < 20:
                    self.send_status({"type": "log", "payload": "Target too small, continuing search."})
                else:
                    det_results = {"bbox": [x1, y1, x2, y2]}
                    self.send_status({"type": "log", "payload": f"Target '{language_description}' found! Box: {det_results['bbox']}"})
                    self.box = det_results["bbox"]
                    det_results['frame'] = frame_bgr.copy()
                    return True, det_results
            
            if self.task_abort_flag.is_set(): break
            
            self.tello.rotate_clockwise(rot_interval)
            total_interval += rot_interval
            time.sleep(0.5)            

        self.send_status({"type": "error", "payload": "Sorry, target not found."})
        
        if self.task_abort_flag.is_set():
            self.send_status({"type": "log", "payload": "Search target ABORTED."})
            self.tello.send_rc_control(0, 0, 0, 0)
        else:
            message = f"Search failed: '{language_description}' not found after 360 deg."
            print(message, flush=True)
            self.send_status({"type": "log", "payload": message})

        return False, None
    
    
    def handle_question_submission(self, question: str):
        """由 server.py 在收到前端回复时调用"""
        print(f"Received question from frontend: {question}") # 服务器日志
        self.vqa_received_question = question
        self.vqa_question_event.set() # 释放等待的 vqa_intime_api 线程
    
    #============================================
    #============= High level APIs ==============
    #============================================
    
    def send_status(self, data):
        """线程安全地向 asyncio 队列发送状态/日志/vqa 消息"""
        try:
            self.loop.call_soon_threadsafe(self.status_queue.put_nowait, data)
        except Exception as e:
            # 这个 print 保留在服务器端用于调试
            print(f"Error sending status to queue: {e}")

    
    @contextmanager
    def hover_during_cloud_request(self):
        """Keep an airborne Tello alive while a stationary cloud request blocks."""
        if self.state != "take off":
            yield
            return

        stop_event = threading.Event()

        def keep_hovering():
            while (not stop_event.is_set() and self.running
                   and self.state == "take off" and not self.task_abort_flag.is_set()):
                try:
                    self.tello.send_rc_control(0, 0, 0, 0)
                except Exception as error:
                    print(f"Cloud-wait keepalive failed: {error}", flush=True)
                    return
                stop_event.wait(timeout=2.0)

        worker = threading.Thread(target=keep_hovering, name="AirStar cloud keepalive", daemon=True)
        worker.start()
        try:
            yield
        finally:
            stop_event.set()
            worker.join()

    def task_sequence_execution_api(self, user_command, execution_history=[]):
        self.task_abort_flag.clear()
        self.send_status({"type": "status", "payload": "BUSY"})
        self.send_status({"type": "log", "payload": f"Starting task: {user_command}"})
        # (MODIFIED) 设置初始 API 名称
        self.send_status({"type": "current_api", "payload": "task_planning"})
        has_land = False
        task_failed = False
        
        try:
            with self.hover_during_cloud_request():
                response = task_planning(user_command, self.state)
            print("===========")
            print(response)
            self.send_status({"type": "log", "payload": f"Task plan: {response}"})
            procedure = json.loads(response)

            for step in procedure["plan"]:
                if "land" in step['api_name']:
                    has_land = True
                if self.task_abort_flag.is_set():
                    self.send_status({"type": "log", "payload": f"Task sequence ABORTED before step: {step['api_name']}"})
                    self.tello.send_rc_control(0, 0, 0, 0)
                    # (MODIFIED) 清除 API 名称
                    self.send_status({"type": "current_api", "payload": "Aborted"})
                    break # 退出 for 循环
                
                message = f"Executing: {step['api_name']}({step['parameters']})"
                print(message, flush=True)
                self.send_status({"type": "log", "payload": message})
                
                # (MODIFIED) 发送当前 API 名称
                self.send_status({"type": "current_api", "payload": step['api_name']})
                
                api_function = getattr(self, step["api_name"])
                parameters = step["parameters"]
                api_function(**parameters)
                time.sleep(1) # 每步间隔1秒
                self.execute_history.append(step["api_name"])

        except Exception as e:
            task_failed = True
            message = f"Error during task execution: {e}"
            print(message, flush=True)
            self.send_status({"type": "log", "payload": message})
            if "motor stop" in str(e).lower():
                self.state = "land"
                self.tello.is_flying = False
            self.tello.send_rc_control(0, 0, 0, 0)
        
        # 任务自然结束（未被中断）
        if not task_failed and not self.task_abort_flag.is_set():
            self.send_status({"type": "log", "payload": "Task sequence finished."})
            
        self.mode = "standby"
        self.send_status({"type": "status", "payload": "IDLE"})
        # (MODIFIED) 清除 API 名称
        final_api = "None"
        if task_failed:
            final_api = "Error"
        elif self.task_abort_flag.is_set():
            final_api = "Aborted"
        self.send_status({"type": "current_api", "payload": final_api})
        self.task_history.append(user_command)
        
        # 如果没有land指令，那么持续发送 rc 0，0，0，0 保持连接，直到下一次任务开始或降落
        if not has_land and self.state == "take off":
            while (self.task_thread is not None and 
                self.task_thread.is_alive() and 
                not self.task_abort_flag.is_set()):
                self.keepalive()


    def vqa_api(self, question="describe the image", is_multi_turn=False):
        self.send_status({"type": "log", "payload": f"VQA requested: '{question}'"})
        
        if not is_multi_turn:
            # (MODIFIED) 设置 API 名称
            self.send_status({"type": "current_api", "payload": "vqa_api"})
        
        
        # 调用 vqa_api 获取答案
        if len(self.conversation_history) > 0:
            h = ""
            for idx, i in enumerate(self.conversation_history):
                h += f"Turn {idx}\n**Question**:\n{i['question']}\n**Answer**:{i['answer']}\n"
            p = "**History conversation:**\n" + h + "\n"
        else:
            p = "**No history conversation.**\n"
            
        if len(self.task_history) > 0:
            p_task = "**Previous Tasks**:\n"
            h_task = ""
            for idx, i in enumerate(self.task_history):
                h_task += f"Task {idx}: {i}\n"
            p_task = p_task + h_task + "\n"
        else:
            p_task = "**No previous tasks.**\n"
        
        p = history_chat_prompt.replace("[H_A]", p_task).replace("[H_C]", p).replace("[Q]", question)
        print(p)    
        
        frame_bgr = self.get_frame()
        with self.hover_during_cloud_request():
            answer = vqa(p, frame_bgr)
        self.conversation_history.append({"question": question, "answer": answer})
        
        # 发送 VQA 结果
        self.send_status({"type": "vqa_result", "question": question, "answer": answer})
        self.send_status({"type": "log", "payload": f"VQA answer: '{answer}'"})
        
        if not is_multi_turn:
            # (MODIFIED) 清除 API 名称
            self.send_status({"type": "current_api", "payload": "None"})
        
        # sleep for read the answer
        with self.hover_during_cloud_request():
            time.sleep(5)
        return answer
    
    
    def vqa_intime_api(self):
        """
        主动向前端请求一个 VQA 问题，并等待回复。
        """
        self.send_status({"type": "log", "payload": "Waiting for user question..."})
        self.send_status({"type": "current_api", "payload": "vqa_intime_api"})
        
        # 1. 清除上一个事件和数据
        self.vqa_question_event.clear()
        self.vqa_received_question = None
        
        keep_alive_stop_event = threading.Event()

        def keep_alive_worker(stop_event):
            """一个在后台运行的函数，用于发送 RC 0000"""
            print("Keep-alive thread started.") # 服务器日志
            while not stop_event.is_set():
                try:
                    # 仅当任务未被中止时才发送
                    if not self.task_abort_flag.is_set():
                        self.tello.send_rc_control(0, 0, 0, 0)
                except Exception as e:
                    print(f"Keep-alive RC command failed: {e}") # 服务器日志
                
                stop_event.wait(timeout=2.0) 
            print("Keep-alive thread stopped.") # 服务器日志

        keep_alive_thread = threading.Thread(target=keep_alive_worker, args=(keep_alive_stop_event,))
        
        try:
            keep_alive_thread.start()
        
            # 3. 向前端发送请求
            self.send_status({"type": "request_question"})
            
            # 4. (MODIFIED) 阻塞线程，但使用循环来检查中止标志
            timeout_seconds = 60.0
            start_time = time.time()
            success = False
            
            while (not success 
                   and (time.time() - start_time) < timeout_seconds 
                   and not self.task_abort_flag.is_set()):
                
                # 等待 100ms，检查是否收到了前端的问题
                success = self.vqa_question_event.wait(timeout=0.1) 
            
            # 5. 检查是否被外部任务中止
            if self.task_abort_flag.is_set():
                self.send_status({"type": "log", "payload": "VQA in-time aborted."})
                self.send_status({"type": "current_api", "payload": "Aborted"})
                return # 'finally' 块会运行

            # 6. 检查是否超时
            if not success or self.vqa_received_question is None:
                self.send_status({"type": "log", "payload": f"VQA in-time failed: No question received (timeout {timeout_seconds}s)."})
                self.send_status({"type": "current_api", "payload": "Error"})
                return # 'finally' 块会运行
                
            # 7. 成功收到问题，调用现有的 vqa_api
            question = self.vqa_received_question
            self.send_status({"type": "log", "payload": f"Received question: '{question}'"})
            
            # 调用现有的 vqa_api。
            # vqa_api 会处理 VQA 结果的发送和 current_api 状态的清除
            self.vqa_api(question) 

        finally:
            # 8. (NEW) 无论如何，都停止“保活”线程
            # 'finally' 块确保了即使函数提前返回 (如 abort 或 timeout)，
            # 这个线程也一定会被停止。
            print("Stopping keep-alive thread...")
            keep_alive_stop_event.set()
            keep_alive_thread.join()
        
    
    def look_at_api(self, object_name_with_attributes):
        # Preserve the original look-at search and height adjustment.
        self.language_description = object_name_with_attributes + '.'
        if "person" not in object_name_with_attributes and "human" not in object_name_with_attributes and "man" not in object_name_with_attributes and "woman" not in object_name_with_attributes:
            if self.tello.get_distance_tof() > 30:
                self.tello.move_down(self.tello.get_distance_tof() - 30)

        self.send_status({"type": "log", "payload": "Starting look-at mode..."})
        self.send_status({"type": "current_api", "payload": "look_at_api"})
        while not self.task_abort_flag.is_set():
            frame_bgr = self.frame
            try:
                det_results = self.grounding_detection(object_name_with_attributes, frame_bgr)
            except RuntimeError as e:
                if 'Quota' in str(e):
                    message = f"DINO-X detection failed: {e}. Stopping task and landing."
                    print(message, flush=True)
                    self.send_status({"type": "log", "payload": message})
                    self.interrupt_and_land()
                    return
                raise
            if det_results is None or len(det_results) == 0:
                self.send_status({"type": "log", "payload": f"No {object_name_with_attributes} found, rotating..."})
                self.box = None
                self.tello.rotate_clockwise(45)
                time.sleep(0.5)
            else:
                x1, y1, x2, y2 = map(int, det_results[0]['bbox'])
                if x2 - x1 < 20 or y2 - y1 < 20:
                    self.send_status({"type": "log", "payload": f"{object_name_with_attributes} too small, continuing search."})
                    continue
                det_results = {"bbox": [x1, y1, x2, y2]}
                self.send_status({"type": "log", "payload": f"{object_name_with_attributes} found! Box: {det_results['bbox']}"})
                self.box = det_results["bbox"]
                det_results['frame'] = frame_bgr.copy()
                self.rotate_to_object(det_results)
                time.sleep(2)
                break

        self.send_status({"type": "log", "payload": "Look-at mode ended."})
        
        
    def vqa_intime_multi_turn_api(self):
        self.send_status({"type": "log", "payload": "Starting multi-turn VQA session..."})
        self.send_status({"type": "current_api", "payload": "vqa_intime_multi_turn_api"})
        
        question = ""
        
        keep_alive_stop_event = threading.Event()
        def keep_alive_worker(stop_event):
            """一个在后台运行的函数，用于发送 RC 0000"""
            print("Keep-alive thread started.") # 服务器日志
            while not stop_event.is_set():
                try:
                    # 仅当任务未被中止时才发送
                    if not self.task_abort_flag.is_set():
                        self.tello.send_rc_control(0, 0, 0, 0)
                except Exception as e:
                    print(f"Keep-alive RC command failed: {e}")
                
                stop_event.wait(timeout=2.0)
            print("Keep-alive thread stopped.") # 服务器日志
        keep_alive_thread = threading.Thread(target=keep_alive_worker, args=(keep_alive_stop_event,))
        
        
        try:
            keep_alive_thread.start()
            
            while not self.task_abort_flag.is_set():
                # 请求一个问题
                self.send_status({"type": "request_question"})
                
                # 等待问题提交
                self.vqa_question_event.clear()
                self.vqa_received_question = None
                
                timeout_seconds = 60.0
                start_time = time.time()
                success = False
                
                while (not success 
                    and (time.time() - start_time) < timeout_seconds 
                    and not self.task_abort_flag.is_set()):
                    
                    success = self.vqa_question_event.wait(timeout=0.1) 
                
                if self.task_abort_flag.is_set():
                    self.send_status({"type": "log", "payload": "Multi-turn VQA session aborted."})
                    break

                if not success or self.vqa_received_question is None:
                    self.send_status({"type": "log", "payload": f"Multi-turn VQA session ended: No question received (timeout {timeout_seconds}s)."})
                    break
                
                question = self.vqa_received_question
                self.send_status({"type": "log", "payload": f"Received question: '{question}'"})
                
                if "finish" in question.lower() or "exit" in question.lower() or "quit" in question.lower() or "end" in question.lower():
                    break
                
                self.vqa_api(question)
            
            self.send_status({"type": "log", "payload": "Multi-turn VQA session ended."})
            self.send_status({"type": "current_api", "payload": "None"})
        
        finally:
            print("Stopping keep-alive thread...")
            keep_alive_stop_event.set()
            keep_alive_thread.join()
    
        
    def keepalive(self):
        # 每2s 发送一个 rc 0，0，0，0 保持连接
        self.tello.send_rc_control(0, 0, 0, 0)
        time.sleep(2)

    
    def gesture_recognition_api(self):
       self.mode = "gesture"
       self.send_status({"type": "status", "payload": "BUSY"})
       self.send_status({"type": "log", "payload": "Starting gesture recognition mode..."})
       
       # (MODIFIED) 设置 API 名称
       self.send_status({"type": "current_api", "payload": "gesture_recognition_api"})
       
       class_name = self.parse_gesture()
       
       while class_name != "Quit" and not self.task_abort_flag.is_set():
            vx, vy, vz = self.move_by_command(class_name)
            self.tello.send_rc_control(int(vx), int(vy), int(vz), 0)
            class_name = self.parse_gesture()
            time.sleep(0.2)

       if self.task_abort_flag.is_set():
           self.send_status({"type": "log", "payload": "Gesture recognition ABORTED."})
       else:
           self.send_status({"type": "log", "payload": "'Quit' gesture detected. Exiting mode."})

       self.tello.send_rc_control(0, 0, 0, 0)
       self.mode = "standby"
       self.send_status({"type": "status", "payload": "IDLE"})
       
       # (MODIFIED) 清除 API 名称
       self.send_status({"type": "current_api", "payload": "None"})
       
    
    def move_to_api(self, object_name_with_attributes):
        self.mode = "searching"
        self.send_status({"type": "log", "payload": f"Searching for: {object_name_with_attributes}"})
        
        if "person" not in object_name_with_attributes and "human" not in object_name_with_attributes and "man" not in object_name_with_attributes and "woman" not in object_name_with_attributes:
            if self.tello.get_distance_tof() > 40:
                self.tello.move_down(self.tello.get_distance_tof() - 30)

        if self.task_abort_flag.is_set(): return
        
        success, det_result = self.search_target(object_name_with_attributes)
        
        if self.task_abort_flag.is_set(): return
        
        if success:
            self.send_status({"type": "log", "payload": "Target found, navigating..."})
            self.move_to_target(det_result)
        else:
            self.send_status({"type": "log", "payload": "Search complete, target not found."})
        

    def takeoff_api(self):
        if self.state == "take off":
            return
        self.send_status({"type": "log", "payload": "Taking off..."})
        self.takeoff()
        self.state = 'take off'
        # time.sleep(2) # 等待稳定
    
    
    def landing_api(self):
        self.send_status({"type": "log", "payload": "Landing..."})
        self.land()
        self.state = "land"

    # --- 用于发起新任务 ---
    def start_new_task(self, instruction, history=[]):
        if self.task_thread and self.task_thread.is_alive():
            self.send_status({"type": "log", "payload": "Interrupting current task..."})
            self.task_abort_flag.set()
            
            self.task_thread.join(timeout=2.0) 
            if self.task_thread.is_alive():
                print("Warning: Task thread did not terminate gracefully.") # 服务器日志
                self.send_status({"type": "log", "payload": "New task skipped while the previous task is still stopping."})
                return
            
            self.tello.send_rc_control(0, 0, 0, 0)
            self.send_status({"type": "log", "payload": "Drone hovering, ready for new task."})
            time.sleep(1) 

        self.send_status({"type": "log", "payload": f"Starting new task: {instruction}"})
        self.task_thread = threading.Thread(
            target=self.task_sequence_execution_api, 
            args=(instruction, history)
        )
        self.task_thread.start()

    # --- 用于侵入式降落和关闭 ---
    def interrupt_and_land(self):
        print("Shutdown command received...") # 服务器日志
        self.task_abort_flag.set()
        
        # 1. 中断当前任务线程（如果存在）
        if self.task_thread and self.task_thread.is_alive():
            print("Interrupting task to land...")
            if self.task_thread is not threading.current_thread():
                self.task_thread.join(timeout=2.0)

        # 2. 降落
        print("Landing drone...")
        try:
            self.tello.send_rc_control(0, 0, 0, 0) 
            self.tello.land()
            self.state = "land"
            self.tello.streamoff()
        except Exception as e:
            print(f"Error during landing: {e}. Attempting emergency stop.")
            try:
                self.tello.emergency() 
            except:
                pass 
        
        print("Landed and stream off.")
        # 停止监控线程的调用将由 server.py 在 finally 中处理

    #============================================
    #========= Monitor and Listeners ============
    #============================================
    def battery_monitor(self):
        while self.running: 
            try:
                battery = self.tello.get_battery()
                # 发送到队列
                self.send_status({"type": "battery", "payload": battery})
            except Exception as e:
                print(f"Battery monitor error: {e}") # 服务器日志
            
            for _ in range(10): # 每 10 秒检查一次
                if not self.running: break
                time.sleep(1)
        print("Battery monitor stopped.") # 服务器日志

    def position_monitor(self):
        """监控无人机位置并发送轨迹数据"""
        # 使用速度积分的相对位置（以速度单位为基准，通常为 cm）
        rel_x = 0.0
        rel_y = 0.0
        last_time = time.time()

        while self.running:
            try:
                now = time.time()
                dt = max(0.0, now - last_time)
                last_time = now

                # 从无人机读取速度（单位通常为 cm/s）
                vx = self.tello.get_speed_x()
                vy = self.tello.get_speed_y()

                # 计算速度大小
                speed_magnitude = 0.0
                if vx is not None and vy is not None:
                    speed_magnitude = float((vx**2 + vy**2)**0.5)

                # 简单积分得到相对位移
                if vx is not None:
                    rel_x += float(vx) * dt
                if vy is not None:
                    rel_y += float(vy) * dt

                # 高度与航向角尽量从传感器读取（若不可用则回退为 0）
                try:
                    z = float(self.tello.get_height())
                except Exception:
                    z = 0.0
                try:
                    yaw = float(self.tello.get_yaw())
                except Exception:
                    yaw = 0.0

                # 发送位置数据到队列（x/y 为相对位移累计值）
                position_data = {
                    "type": "position",
                    "payload": {
                        "x": rel_x,
                        "y": rel_y,
                        "z": z,
                        "yaw": yaw,
                        "speed": speed_magnitude,
                        "timestamp": now
                    }
                }
                # print(position_data)
                self.send_status(position_data)

            except Exception as e:
                print(f"Position monitor error: {e}") # 服务器日志

            # 每0.5秒更新一次位置
            for _ in range(5):
                if not self.running: break
                time.sleep(0.1)
        print("Position monitor stopped.") # 服务器日志

    def visual_monitor(self):
        while self.running: 
            try:
                if self.frame_read is not None:
                    # 1. DJITelloPy exposes RGB frames from PyAV.
                    raw_frame = self.frame_read.frame 
                    if raw_frame is None:
                        time.sleep(0.01)
                        continue
                    
                    # 2. 更新 self.frame (干净的 BGR 帧)，供 VQA 和 DINO 使用
                    self.frame = cv2.cvtColor(raw_frame, cv2.COLOR_RGB2BGR)
                    
                    # 3. 创建一个副本 (BGR) 用于绘制
                    display_frame = self.frame.copy()
                    
                    if self.box is not None:
                        try:
                            x1, y1, x2, y2 = map(int, self.box)
                            # 4. 在副本上绘制
                            cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        except Exception as e:
                            print(f"Error drawing box: {e}, box data: {self.box}")
                            self.box = None
                    
                    # 5. 将带图的 BGR 帧编码为 JPEG
                    _, buffer = cv2.imencode('.jpg', display_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    jpg_as_text = base64.b64encode(buffer).decode('utf-8')
                    
                    # 6. 放入视频队列，如果满了则丢弃帧
                    try:
                        self.video_queue.put_nowait(jpg_as_text)
                    except queue.Full:
                        pass # 丢弃帧以保持低延迟

            except Exception as e:
                print(f"Visual monitor error: {e}") # 服务器日志
            
            time.sleep(0.03) # 约 30fps
        print("Visual monitor stopped.") # 服务器日志
    
    # --- 新的生命周期方法 ---
    def start_monitoring_threads(self):
        """启动所有监控线程"""
        self.running = True
        
        self.battery_thread = threading.Thread(target=self.battery_monitor)
        self.monitor_thread = threading.Thread(target=self.visual_monitor)
        self.position_thread = threading.Thread(target=self.position_monitor)
        
        self.monitor_thread.start()
        self.battery_thread.start()
        self.position_thread.start()
        print("Monitoring threads started.") # 服务器日志
    
    def stop_monitoring_threads(self):
        """停止监控线程"""
        self.running = False
        if hasattr(self, 'monitor_thread') and self.monitor_thread.is_alive():
            self.monitor_thread.join()
        if hasattr(self, 'battery_thread') and self.battery_thread.is_alive():
            self.battery_thread.join()
        if hasattr(self, 'position_thread') and self.position_thread.is_alive():
            self.position_thread.join()
        print("Monitoring threads stopped.") # 服务器日志
