#!/usr/bin/env python3
"""
测试视频帧提取功能
"""

import sys
import os

# 将当前目录添加到Python路径，以便导入模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 导入meeting_attention中的函数
from meeting_attention import extract_video_frames

def test_frame_extraction():
    """测试视频帧提取功能"""
    print("="*60)
    print("测试视频帧提取功能")
    print("="*60)
    
    # 测试视频文件
    video_path = "meeting_attention_video.mp4"
    if not os.path.exists(video_path):
        print(f"[ERROR] 测试视频文件不存在: {video_path}")
        return False
    
    print(f"测试视频: {video_path}")
    print(f"文件大小: {os.path.getsize(video_path)} 字节")
    
    # 测试提取帧
    print("\n[TEST] 提取5帧...")
    frames = extract_video_frames(video_path, num_frames=5)
    
    print(f"提取结果: {len(frames)} 帧")
    
    if frames:
        print(f"第一帧base64长度: {len(frames[0])} 字符")
        print(f"前50字符: {frames[0][:50]}...")
        return True
    else:
        print("[FAIL] 未能提取任何帧")
        return False
    
    print("\n[TEST] 提取8帧...")
    frames = extract_video_frames(video_path, num_frames=8)
    print(f"提取结果: {len(frames)} 帧")

if __name__ == "__main__":
    success = test_frame_extraction()
    
    print("\n" + "="*60)
    if success:
        print("[OK] 视频帧提取测试成功")
    else:
        print("[FAIL] 视频帧提取测试失败")
    print("="*60)