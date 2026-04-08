#!/usr/bin/env python3
"""
测试本地 Ollama 的 OpenAI 兼容 API 是否支持视频分析
"""

import os
import base64
import time
from openai import OpenAI

def test_ollama_video():
    """测试 Ollama API 的视频处理能力"""
    print("[TEST] 开始测试本地 Ollama API 的视频支持")
    
    # 配置本地 Ollama
    config = {
        "type": "local",
        "name": "本地Ollama",
        "api_key": "ollama",
        "base_url": "http://localhost:11434/v1",
        "model": "qwen3-vl:8b",
        "requires_auth": False
    }
    
    # 初始化客户端
    client_kwargs = {}
    if config['api_key']:
        client_kwargs['api_key'] = config['api_key']
    if config['base_url']:
        client_kwargs['base_url'] = config['base_url']
    
    try:
        client = OpenAI(**client_kwargs)
        print(f"[OK] 客户端初始化成功: {config['base_url']}")
        print(f"[MODEL] 使用模型: {config['model']}")
    except Exception as e:
        print(f"[FAIL] 客户端初始化失败: {e}")
        return False
    
    # 读取测试视频文件（使用现有视频的一小段或创建一个简单的）
    video_path = "meeting_attention_video.mp4"
    if not os.path.exists(video_path):
        print(f"[FAIL] 测试视频文件不存在: {video_path}")
        # 尝试使用一个图像文件作为备选
        return test_ollama_image(config)
    
    try:
        with open(video_path, "rb") as f:
            video_data = base64.b64encode(f.read()).decode("utf-8")
        print(f"[OK] 视频文件读取成功: {os.path.getsize(video_path)} 字节")
    except Exception as e:
        print(f"[FAIL] 视频文件读取失败: {e}")
        return False
    
    # 构建提示词
    prompt = "这是一段会议视频。请描述你看到的场景。"
    
    print("[SEND] 发送 API 请求...")
    
    try:
        start_time = time.time()
        completion = client.chat.completions.create(
            model=config['model'],
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "video_url",
                            "video_url": {
                                "url": f"data:video/mp4;base64,{video_data}"
                            }
                        },
                        {
                            "type": "text",
                            "text": prompt
                        }
                    ]
                }
            ],
            max_tokens=500,
            timeout=30
        )
        elapsed = time.time() - start_time
        
        response = completion.choices[0].message.content
        print(f"[OK] API 调用成功 (耗时: {elapsed:.2f}s)")
        print(f"[RESP] 模型回复:\n{response}")
        return True
        
    except Exception as e:
        print(f"[FAIL] API 调用失败: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        
        # 尝试使用图像作为备选
        print("\n[RETRY] 尝试使用图像输入...")
        return test_ollama_image(config)

def test_ollama_image(config):
    """测试 Ollama API 的图像处理能力"""
    print("[IMG]  测试图像输入...")
    
    # 创建一个简单的测试图像（使用 OpenCV 生成）
    try:
        import cv2
        import numpy as np
        
        # 生成一个简单的测试图像
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        cv2.putText(img, "Test", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # 保存临时图像文件
        temp_path = "test_image.jpg"
        cv2.imwrite(temp_path, img)
        print(f"[OK] 创建测试图像: {temp_path}")
        
        with open(temp_path, "rb") as f:
            image_data = base64.b64encode(f.read()).decode("utf-8")
        
        # 初始化客户端
        client_kwargs = {}
        if config['api_key']:
            client_kwargs['api_key'] = config['api_key']
        if config['base_url']:
            client_kwargs['base_url'] = config['base_url']
        
        client = OpenAI(**client_kwargs)
        
        # 发送图像请求
        completion = client.chat.completions.create(
            model=config['model'],
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_data}"
                            }
                        },
                        {
                            "type": "text",
                            "text": "请描述这张图片的内容。"
                        }
                    ]
                }
            ],
            max_tokens=100,
            timeout=30
        )
        
        response = completion.choices[0].message.content
        print(f"[OK] 图像 API 调用成功")
        print(f"[RESP] 模型回复:\n{response}")
        
        # 清理临时文件
        os.remove(temp_path)
        return True
        
    except Exception as e:
        print(f"[FAIL] 图像 API 调用失败: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("="*60)
    print("本地 Ollama API 图像支持测试")
    print("="*60)
    
    config = {
        "type": "local",
        "name": "本地Ollama",
        "api_key": "ollama",
        "base_url": "http://localhost:11434/v1",
        "model": "qwen3-vl:8b",
        "requires_auth": False
    }
    
    success = test_ollama_image(config)
    
    print("\n" + "="*60)
    if success:
        print("[OK] 测试成功！本地 Ollama API 可以处理图像输入")
    else:
        print("[FAIL] 测试失败，需要调整 API 调用方式")
    print("="*60)