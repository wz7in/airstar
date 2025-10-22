import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import asyncio
import queue # 使用标准库的 queue.Queue
import os

# 导入修改后的 AirStar
from airstar_server import AirStar 

app = FastAPI()

# 挂载静态文件服务
app.mount("/static", StaticFiles(directory="."), name="static")

# HTML 内容将从 index.html 文件加载
try:
    with open("index.html", "r", encoding="utf-8") as f:
        html_content = f.read()
except FileNotFoundError:
    html_content = "<h1>Error: index.html not found</h1>"


@app.get("/")
async def get():
    """提供前端 HTML 页面"""
    return HTMLResponse(html_content)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """处理 WebSocket 连接"""
    await websocket.accept()
    
    # 获取当前的 asyncio 循环
    loop = asyncio.get_event_loop()
    
    # 创建队列用于从 AirStar 线程接收数据
    # status_queue 用于日志、vqa、状态、电池
    status_queue = asyncio.Queue() 
    # video_queue 用于视频帧 (使用标准库队列，因为 put 是在线程中调用的)
    # 限制大小为 2，只保留最新帧，防止延迟积压
    video_queue = queue.Queue(maxsize=2) 
    
    airstar = None
    try:
        # 初始化 AirStar，传入循环和队列
        print("Initializing AirStar...")
        airstar = AirStar(loop, status_queue, video_queue)
        airstar.start_monitoring_threads()
        print("AirStar is ready.")
        
        # 启动时发送一个初始任务（如果有）
        # airstar.start_new_task("Take off and hover.")
        
        # 1. 任务：从队列中读取数据并发送到客户端
        async def send_updates_to_client():
            while True:
                # 检查状态队列 (非阻塞)
                try:
                    status_msg = status_queue.get_nowait()
                    await websocket.send_json(status_msg)
                except asyncio.QueueEmpty:
                    pass
                
                # 检查视频队列 (非阻塞)
                try:
                    video_frame_b64 = video_queue.get_nowait()
                    await websocket.send_json({"type": "video", "payload": video_frame_b64})
                except queue.Empty:
                    pass
                
                await asyncio.sleep(0.01) # 稍微让出控制权

        # 2. 任务：从客户端接收命令
        async def receive_commands_from_client():
            while True:
                data = await websocket.receive_json()
                if data["type"] == "task":
                    instruction = data["payload"]
                    print(f"Received task: {instruction}")
                    # 在 AirStar 的线程池中运行新任务
                    airstar.start_new_task(instruction, [])
                
                elif data["type"] == "land":
                    print("Received emergency land command.")
                    # 这个函数会停止所有线程并降落
                    airstar.interrupt_and_land()
                    # 停止发送更新
                    raise WebSocketDisconnect("Landing command received")
                
                elif data["type"] == "submit_question":
                    question = data["payload"]
                    print(f"Received question submission: {question}")
                    if airstar:
                        # 将问题传递给 AirStar 实例
                        airstar.handle_question_submission(question)

        # 并发运行这两个任务
        await asyncio.gather(
            send_updates_to_client(),
            receive_commands_from_client()
        )

    except WebSocketDisconnect:
        print("Client disconnected.")
    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        # 确保无人机在断开连接或出错时降落
        if airstar:
            print("Shutting down AirStar...")
            airstar.interrupt_and_land() # 停止任务、降落
            airstar.stop_monitoring_threads() # 停止监控
        print("WebSocket connection closed.")

if __name__ == "__main__":
    # 运行服务器
    uvicorn.run(app, host="0.0.0.0", port=8000)