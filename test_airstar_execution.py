import contextlib
import base64
import io
import json
import threading
import unittest
from unittest.mock import Mock, call, patch

import cv2
import numpy as np

from airstar_server import AirStar


class AirStarExecutionTests(unittest.TestCase):
    def make_drone(self):
        drone = AirStar.__new__(AirStar)
        drone.tello = Mock()
        drone.task_abort_flag = threading.Event()
        drone.task_thread = None
        drone.running = True
        drone.state = "take off"
        drone.frame = None
        drone.task_history = []
        drone.execute_history = []
        drone.conversation_history = []
        drone.messages = []
        drone.send_status = drone.messages.append
        return drone

    def test_shutdown_from_task_thread_lands_without_joining_itself(self):
        drone = self.make_drone()
        errors = []

        def shutdown():
            try:
                drone.interrupt_and_land()
            except Exception as error:
                errors.append(error)

        drone.task_thread = threading.Thread(target=shutdown)
        with contextlib.redirect_stdout(io.StringIO()):
            drone.task_thread.start()
            drone.task_thread.join(timeout=3)

        self.assertFalse(drone.task_thread.is_alive())
        self.assertEqual(errors, [])
        drone.tello.land.assert_called_once_with()
        drone.tello.streamoff.assert_called_once_with()
        self.assertEqual(drone.state, "land")

    def test_quota_failure_stops_later_steps_and_lands(self):
        drone = self.make_drone()
        drone.grounding_detection = Mock(side_effect=RuntimeError("Token out of Quota"))
        drone.vqa_api = Mock()
        plan = {"plan": [
            {"api_name": "search_target", "parameters": {"language_description": "box"}},
            {"api_name": "vqa_api", "parameters": {"question": "Describe the box"}},
        ]}
        output = io.StringIO()
        drone.task_thread = threading.Thread(
            target=drone.task_sequence_execution_api, args=("Find the box",)
        )

        with patch("airstar_server.task_planning", return_value=json.dumps(plan)), \
                patch("airstar_server.time.sleep"), contextlib.redirect_stdout(output):
            drone.task_thread.start()
            drone.task_thread.join(timeout=3)

        self.assertFalse(drone.task_thread.is_alive())
        drone.tello.land.assert_called_once_with()
        drone.vqa_api.assert_not_called()
        self.assertIn("Token out of Quota", output.getvalue())
        self.assertNotIn("cannot join current thread", output.getvalue())

    def test_failed_api_is_reported_as_failure(self):
        drone = self.make_drone()
        drone.inspect_api = Mock(side_effect=RuntimeError("Detection service failed"))
        plan = {"plan": [{"api_name": "inspect_api", "parameters": {}}]}
        drone.task_thread = threading.Thread()
        output = io.StringIO()

        with patch("airstar_server.task_planning", return_value=json.dumps(plan)), \
                contextlib.redirect_stdout(output):
            drone.task_sequence_execution_api("Inspect")

        self.assertIn("Detection service failed", output.getvalue())
        self.assertNotIn(
            {"type": "log", "payload": "Task sequence finished."}, drone.messages
        )
        self.assertIn({"type": "current_api", "payload": "Error"}, drone.messages)

    def test_plan_runs_without_an_extra_detection_request(self):
        drone = self.make_drone()
        drone.state = "land"
        drone.grounding_detection = Mock(return_value=[])
        drone.takeoff = Mock()
        drone.land = Mock()
        drone.move_to_api = Mock()
        plan = {"plan": [
            {"api_name": "takeoff_api", "parameters": {}},
            {"api_name": "move_to_api", "parameters": {"object_name_with_attributes": "box"}},
            {"api_name": "landing_api", "parameters": {}},
        ]}
        drone.task_thread = threading.Thread()

        with patch("airstar_server.task_planning", return_value=json.dumps(plan)), \
                patch("airstar_server.time.sleep"), \
                contextlib.redirect_stdout(io.StringIO()):
            drone.task_sequence_execution_api("Find the box and land")

        drone.grounding_detection.assert_not_called()
        drone.takeoff.assert_called_once_with()
        drone.move_to_api.assert_called_once_with(object_name_with_attributes="box")
        drone.land.assert_called_once_with()
        self.assertEqual(drone.execute_history, ["takeoff_api", "move_to_api", "landing_api"])
        self.assertIn({"type": "current_api", "payload": "None"}, drone.messages)

    def test_takeoff_failure_keeps_grounded_state(self):
        drone = self.make_drone()
        drone.state = "land"
        drone.takeoff = Mock(side_effect=RuntimeError("takeoff rejected"))

        with self.assertRaisesRegex(RuntimeError, "takeoff rejected"):
            drone.takeoff_api()

        self.assertEqual(drone.state, "land")

    def test_vqa_sends_hover_commands_while_waiting_for_cloud(self):
        drone = self.make_drone()
        drone.get_frame = Mock(return_value=None)
        sent_twice = threading.Event()
        calls = []

        def record_hover(*channels):
            calls.append(channels)
            if len(calls) >= 2:
                sent_twice.set()

        def slow_vqa(*_):
            self.assertTrue(sent_twice.wait(timeout=3), "Cloud wait must keep Tello alive")
            return "A cardboard box"

        drone.tello.send_rc_control.side_effect = record_hover
        with patch("airstar_server.vqa", side_effect=slow_vqa), \
                patch("airstar_server.time.sleep"), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(drone.vqa_api("Describe the scene"), "A cardboard box")

        self.assertTrue(all(channels == (0, 0, 0, 0) for channels in calls))
        self.assertFalse(any(t.name == "AirStar cloud keepalive" for t in threading.enumerate()))

    def test_grounded_cloud_request_sends_no_hover_commands(self):
        drone = self.make_drone()
        drone.state = "land"
        drone.get_frame = Mock(return_value=None)

        with patch("airstar_server.vqa", return_value="A box"), \
                patch("airstar_server.time.sleep"), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(drone.vqa_api("Describe the scene"), "A box")

        drone.tello.send_rc_control.assert_not_called()

    def test_detection_sends_hover_commands_until_cloud_error(self):
        import numpy as np

        drone = self.make_drone()
        heartbeat = threading.Event()
        drone.tello.send_rc_control.side_effect = lambda *_: heartbeat.set()
        drone.dino_client = Mock()

        def slow_detection(_task):
            self.assertTrue(heartbeat.wait(timeout=1), "Detection must keep Tello alive")
            raise RuntimeError("Detection service failed")

        drone.dino_client.run_task.side_effect = slow_detection
        with patch("airstar_server.V2Task"):
            with self.assertRaisesRegex(RuntimeError, "Detection service failed"):
                drone.grounding_detection("box", np.zeros((32, 32, 3), dtype=np.uint8))

        self.assertFalse(any(t.name == "AirStar cloud keepalive" for t in threading.enumerate()))

    def test_replanning_while_airborne_keeps_connection_alive(self):
        drone = self.make_drone()
        drone.task_thread = threading.Thread()
        heartbeat = threading.Event()
        observed_heartbeat = []
        drone.tello.send_rc_control.side_effect = lambda *_: heartbeat.set()

        def slow_planning(*_):
            observed_heartbeat.append(heartbeat.wait(timeout=1))
            return '{"plan":[]}'

        with patch("airstar_server.task_planning", side_effect=slow_planning), \
                contextlib.redirect_stdout(io.StringIO()):
            drone.task_sequence_execution_api("Inspect again")

        self.assertEqual(observed_heartbeat, [True])

    def test_motor_stop_response_resets_airborne_state(self):
        drone = self.make_drone()
        drone.task_thread = threading.Thread()
        drone.move_to_api = Mock(side_effect=RuntimeError("cw 16 failed: error Motor stop"))
        plan = {"plan": [{"api_name": "move_to_api", "parameters": {}}]}

        with patch("airstar_server.task_planning", return_value=json.dumps(plan)), \
                contextlib.redirect_stdout(io.StringIO()):
            drone.task_sequence_execution_api("Approach the box")

        self.assertEqual(drone.state, "land")
        self.assertIs(drone.tello.is_flying, False)

    def test_tello_rgb_frame_retains_colors_in_detection_request(self):
        drone = self.make_drone()
        drone.state = "land"
        rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        rgb[:, :, 0] = 255
        drone.tello.get_frame_read.return_value.frame = rgb
        drone.dino_client = Mock()
        drone.init_tello()

        with patch("airstar_server.V2Task") as task_factory:
            drone.grounding_detection("red box", drone.frame)

        encoded = task_factory.call_args.kwargs["api_body"]["image"].split(",", 1)[1]
        jpeg = cv2.imdecode(np.frombuffer(base64.b64decode(encoded), dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertGreater(int(jpeg[16, 16, 2]), 240)
        self.assertLess(int(jpeg[16, 16, 0]), 10)

    def test_get_frame_returns_an_independent_bgr_copy(self):
        drone = self.make_drone()
        drone.frame = np.full((8, 8, 3), (10, 20, 240), dtype=np.uint8)
        frame = drone.get_frame()

        np.testing.assert_array_equal(frame, drone.frame)
        frame[:] = 0
        self.assertEqual(tuple(drone.frame[0, 0]), (10, 20, 240))

    def test_video_monitor_keeps_detection_and_preview_colors_consistent(self):
        drone = self.make_drone()
        rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        rgb[:, :, 0] = 255
        drone.frame_read = Mock(frame=rgb)
        drone.box = None
        drone.video_queue = Mock()

        def stop_after_frame(_frame):
            drone.running = False

        drone.video_queue.put_nowait.side_effect = stop_after_frame
        with patch("airstar_server.time.sleep"), contextlib.redirect_stdout(io.StringIO()):
            drone.visual_monitor()

        self.assertEqual(tuple(drone.frame[16, 16]), (0, 0, 255))
        encoded = drone.video_queue.put_nowait.call_args.args[0]
        jpeg = cv2.imdecode(np.frombuffer(base64.b64decode(encoded), dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertGreater(int(jpeg[16, 16, 2]), 240)

    def test_empty_search_result_preserves_remaining_plan(self):
        drone = self.make_drone()
        drone.task_thread = threading.Thread()
        drone.tello.get_distance_tof.return_value = 74
        drone.search_target = Mock(return_value=(False, None))
        drone.vqa_api = Mock()
        plan = {"plan": [
            {"api_name": "move_to_api", "parameters": {"object_name_with_attributes": "box"}},
            {"api_name": "vqa_api", "parameters": {"question": "Describe the box"}},
            {"api_name": "landing_api", "parameters": {}},
        ]}

        with patch("airstar_server.task_planning", return_value=json.dumps(plan)), \
                patch("airstar_server.time.sleep"), \
                contextlib.redirect_stdout(io.StringIO()):
            drone.task_sequence_execution_api("Find the box and land there")

        drone.vqa_api.assert_called_once_with(question="Describe the box")
        drone.tello.land.assert_called_once_with()
        self.assertIn({"type": "current_api", "payload": "None"}, drone.messages)

    def test_object_navigation_preserves_original_height_adjustment(self):
        drone = self.make_drone()
        drone.tello.get_distance_tof.return_value = 100
        detection = {"bbox": [10, 10, 80, 80]}
        drone.search_target = Mock(return_value=(True, detection))
        drone.move_to_target = Mock()

        drone.move_to_api("cardboard box")

        drone.tello.move_down.assert_called_once_with(70)
        drone.move_to_target.assert_called_once_with(detection)

    def test_move_to_api_turns_then_commands_one_meter_of_forward_travel(self):
        drone = self.make_drone()
        drone.frame = np.zeros((240, 320, 3), dtype=np.uint8)
        drone.h_fov = 66.08
        drone.tello.get_distance_tof.return_value = 30
        drone.grounding_detection = Mock(return_value=[{"bbox": [150, 70, 230, 160]}])
        drone.tracker = Mock()
        drone.tracker.infer.return_value = (False, (0, 0, 0, 0), 0.0)
        drone.tello.send_command_with_return.return_value = "ok"

        with patch("airstar_server.time.sleep"), contextlib.redirect_stdout(io.StringIO()):
            drone.move_to_api("brown box")

        self.assertEqual(drone.tello.mock_calls, [
            call.get_distance_tof(),
            call.rotate_clockwise(6),
            call.send_command_with_return("forward 100"),
        ])
        self.assertIsNone(drone.box)
        self.assertEqual(drone.mode, "standby")

    def test_move_to_target_does_not_advance_toward_a_box_at_the_bottom_edge(self):
        drone = self.make_drone()
        drone.frame = np.zeros((240, 320, 3), dtype=np.uint8)
        drone.h_fov = 66.08
        drone.tracker = Mock()
        drone.tracker.infer.return_value = (True, (121, 144, 80, 80), 0.9)
        detection = {"bbox": [121, 144, 201, 224], "frame": drone.frame}

        with patch("airstar_server.time.sleep"):
            drone.move_to_target(detection)

        drone.tello.send_command_with_return.assert_not_called()
        drone.tello.send_rc_control.assert_not_called()

    def test_move_to_target_does_not_repeat_a_forward_command_without_an_ack(self):
        drone = self.make_drone()
        drone.frame = np.zeros((240, 320, 3), dtype=np.uint8)
        drone.h_fov = 66.08
        drone.tracker = Mock()
        drone.tracker.infer.return_value = (False, (0, 0, 0, 0), 0.0)
        drone.tello.send_command_with_return.return_value = "Did not receive a response"
        detection = {"bbox": [121, 70, 201, 160], "frame": drone.frame}

        with patch("airstar_server.time.sleep"):
            with self.assertRaisesRegex(RuntimeError, "forward 100 failed"):
                drone.move_to_target(detection)

        drone.tello.send_command_with_return.assert_called_once_with("forward 100")
        drone.tello.rotate_clockwise.assert_not_called()
        drone.tello.rotate_counter_clockwise.assert_not_called()

    def test_start_new_task_does_not_overlap_a_task_still_waiting_for_tello(self):
        drone = self.make_drone()
        running_task = Mock()
        running_task.is_alive.return_value = True
        drone.task_thread = running_task

        with patch("airstar_server.threading.Thread"), patch("airstar_server.time.sleep"), \
                contextlib.redirect_stdout(io.StringIO()):
            drone.start_new_task("Fly to the next box")

        self.assertIs(drone.task_thread, running_task)
        self.assertTrue(drone.task_abort_flag.is_set())

    def test_look_at_preserves_original_height_adjustment(self):
        drone = self.make_drone()
        drone.frame = np.zeros((240, 320, 3), dtype=np.uint8)
        drone.tello.get_distance_tof.return_value = 100
        drone.grounding_detection = Mock(return_value=[{"bbox": [100, 70, 220, 180]}])
        drone.rotate_to_object = Mock()

        with patch("airstar_server.time.sleep"):
            drone.look_at_api("cardboard box")

        drone.tello.move_down.assert_called_once_with(70)
        drone.rotate_to_object.assert_called_once()

    def test_tiny_detection_does_not_create_an_unbounded_search(self):
        drone = self.make_drone()
        drone.frame = np.zeros((240, 320, 3), dtype=np.uint8)
        attempts = []

        def tiny_detection(*_):
            attempts.append(1)
            if len(attempts) > 8:
                drone.task_abort_flag.set()
            return [{"bbox": [10, 10, 15, 15]}]

        drone.grounding_detection = tiny_detection
        with patch("airstar_server.time.sleep"), contextlib.redirect_stdout(io.StringIO()):
            result = drone.search_target("box")

        self.assertEqual(result, (False, None))
        self.assertEqual(len(attempts), 8)
        self.assertEqual(drone.tello.rotate_clockwise.call_count, 8)
        self.assertFalse(drone.task_abort_flag.is_set())


if __name__ == "__main__":
    unittest.main()
