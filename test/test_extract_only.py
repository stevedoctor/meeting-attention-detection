#!/usr/bin/env python3
"""
仅测试视频帧提取功能（不导入整个meeting_attention模块）
"""

import cv2
import base64
import os

def extract_video_frames(video_path, num_frames=5):
    """从视频中提取关键帧并编码为base64格式的JPEG图像"""
    import cv2
    import base64
    
    frames_base64 = []
    
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[ERROR] 无法打开视频文件: {video_path}")
            return frames_base64
        
        # 获取视频总帧数
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        if total_frames <= 0:
            print(f"[ERROR] 视频文件无效或帧数为0: {video_path}")
            cap.release()
            return frames_base64
        
        # 均匀采样帧索引
        if total_frames <= num_frames:
            # 视频帧数少，提取所有帧
            frame_indices = list(range(total_frames))
        else:
            # 均匀采样
            step = max(1, total_frames // num_frames)
            frame_indices = [i * step for i in range(min(num_frames, total_frames))]
            frame_indices = [min(idx, total_frames-1) for idx in frame_indices]
        
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                # 将帧编码为JPEG格式的base64
                _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                img_base64 = base64.b64encode(buffer).decode('utf-8')
                frames_base64.append(img_base64)
        
        cap.release()
        print(f"[INFO] 从视频提取 {len(frames_base64)} 帧 (总帧数: {total_frames}, FPS: {fps:.1f})")
        
    except Exception as e:
        print(f"[ERROR] 提取视频帧失败: {e}")
        import traceback
        traceback.print_exc()
    
    return frames_base64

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
    print("\n[TEST] 提取6帧...")
    frames = extract_video_frames(video_path, num_frames=6)
    
    print(f"提取结果: {len(frames)} 帧")
    
    if frames:
        print(f"第一帧base64长度: {len(frames[0])} 字符")
        print(f"前50字符: {frames[0][:50]}...")
        
        # 测试是否可以解码
        try:
            img_data = base64.b64decode(frames[0])
            print(f"解码成功: {len(img_data)} 字节图像数据")
            return True
        except Exception as e:
            print(f"解码失败: {e}")
            return False
    else:
        print("[FAIL] 未能提取任何帧")
        return False

if __name__ == "__main__":
    success = test_frame_extraction()
    
    print("\n" + "="*60)
    if success:
        print("[OK] 视频帧提取测试成功")
    else:
        print("[FAIL] 视频帧提取测试失败")
    print("="*60)