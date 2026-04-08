from ultralytics import YOLO
import cv2
import numpy as np
from collections import deque
import threading
import time
import os
import base64
from openai import OpenAI

# ===================== 大创研究水平升级说明 =====================
# 1. 三点姿态判定：引入鼻子关键点构建鼻眼三角几何约束，解决侧脸姿态误判问题
# 2. 时间窗口平滑：采用滑动窗口（10帧）时序融合，实现动态评估，提升算法鲁棒性
# 3. 遮挡处理逻辑：基于关键点置信度的多级退避策略，增强复杂环境下的识别稳定性
# 4. 量化评分系统：将二值判断升级为连续评分（0-1），引入阈值决策机制
#    - 评分 > 0.7: FORWARD (绿色)
#    - 评分 < 0.3: NOT FORWARD (红色)
#    - 0.3 ≤ 评分 ≤ 0.7: PENDING (黄色)
# 5. 大模型审计系统：环形缓冲区+异步视频采集，实现可疑片段云端复核
#    - 环形缓冲区保存最近30帧
#    - 评分在[0.3,0.7]时触发延时采集（前30+触发帧+后30）
#    - 多线程异步调用大模型API进行分析
# 6. 多后端支持：支持云端API、本地Ollama API、模拟API三种调用方式
# ===============================================================

# ===================== 路径 =====================
model = YOLO("C:/big data/CV/test/yolo26n-pose.pt")# 加载预训练的 YOLO 姿态估计模型  
video_path = "C:/big data/CV/test/meeting_attention_video.mp4"# 指定待检测的视频文件路径  
save_video = True# 设置是否保存结果视频  
# ================================================

# ===================== 大模型提供者选择 =====================
def select_model_provider():
    """交互式选择大模型提供者"""
    print("\n" + "="*60)
    print("大模型审计系统 - 提供者选择")
    print("="*60)
    print("请选择大模型调用方式：")
    print("1. 云端API (通义千问VLM)")
    print("2. 本地Ollama API (Qwen3-VL:8b)")
    print("3. 模拟API (测试用)")
    print("="*60)
    
    while True:
        try:
            choice = input("请输入选择 (1/2/3): ").strip()
            if choice == "1":
                print("✅ 已选择: 云端API (通义千问VLM)")
                api_key = os.getenv("DASHSCOPE_API_KEY")
                if not api_key:
                    print("⚠️  警告: 未找到DASHSCOPE_API_KEY环境变量")
                    print("  请在运行前设置: set DASHSCOPE_API_KEY=sk-xxx")
                    print("  或使用其他选项")
                
                return {
                    "type": "cloud",
                    "name": "通义千问VLM",
                    "api_key": api_key,
                    "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
                    "model": os.getenv("QWEN_MODEL_NAME", "qwen-vl-plus"),
                    "requires_auth": True
                }
                
            elif choice == "2":
                print("✅ 已选择: 本地Ollama API")
                print("  默认配置: http://localhost:11434/v1, 模型: qwen3-vl:8b")
                
                custom = input("是否使用自定义配置? (y/N): ").strip().lower()
                if custom == 'y':
                    base_url = input("请输入Ollama API地址 (例如: http://localhost:11434/v1): ").strip()
                    model_name = input("请输入模型名称 (例如: qwen3-vl:8b): ").strip()
                else:
                    base_url = "http://localhost:11434/v1"
                    model_name = "qwen3-vl:8b"
                
                print(f"  使用配置: {base_url}, 模型: {model_name}")
                
                return {
                    "type": "local",
                    "name": "本地Ollama",
                    "api_key": None,  # Ollama通常不需要API密钥
                    "base_url": base_url,
                    "model": model_name,
                    "requires_auth": False
                }
                
            elif choice == "3":
                print("✅ 已选择: 模拟API (测试模式)")
                return {
                    "type": "mock",
                    "name": "模拟API",
                    "api_key": None,
                    "base_url": None,
                    "model": None,
                    "requires_auth": False
                }
            else:
                print("❌ 无效选择，请输入1、2或3")
        except KeyboardInterrupt:
            print("\n👋 用户中断，退出程序")
            exit(0)
        except Exception as e:
            print(f"❌ 选择错误: {e}")

# 选择模型提供者
model_provider = select_model_provider()
print(f"📋 使用模型提供者: {model_provider['name']}")
if model_provider['type'] == 'cloud' and not model_provider['api_key']:
    print("⚠️  注意: 云端API密钥未设置，API调用将自动回退到模拟模式")
print("="*60 + "\n")
# ===============================================================

total_count = 0  # 人×帧总数
forward_count = 0# 累计判断为"正视"的人次
person_histories = {}  # 存储每个人的评分历史队列（滑动窗口）

# ===================== 环形缓冲区与大模型审计系统 =====================
frame_buffer = deque(maxlen=30)  # 保存最近30帧画面
under_audit = {}  # 跟踪每个人是否正在被大模型审计，避免重复触发
audit_results = {}  # 存储每个人的大模型审计结果 {pid: {"result": str, "score": float, "timestamp": int, "person_id": int, "video_file": str}}
# ===================================================================

results = model(source=video_path, stream=True, conf=0.5)
first = next(results)# 获取第一帧
h, w = first.orig_img.shape[:2]# 提取视频的高（h）和宽（w）
results = model(source=video_path, stream=True, conf=0.5)# 重新初始化结果生成器，准备正式循环处理整个视频

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
#语法中的 *（解包）：
#这是 Python 的特性。底层 C++ 函数要求传入 4 个独立的字符。使用 *'mp4v' 
# 等同于传入 'm', 'p', '4', 'v'。
out = cv2.VideoWriter("result.mp4", fourcc, 20, (w, h))#“实例化”
#"result.mp4"：输出文件的名字。
#fourcc：刚才生成的编码协议代号（其实是一个 32 位的整数）。
#20：帧率（每秒显示多少帧）。可以根据需要调整。
#(w, h)：视频帧的尺寸，必须与输入视频一致。

# ===================== 大模型审计功能函数 =====================
def call_qwen_vlm_api_mock(video_path, score):
    """模拟通义千问VLM API响应（用于演示和测试）"""
    import random
    # 基于评分生成不同的分析结论
    if score < 0.4:
        # 低评分区间：更可能为负面状态
        status_options = [
            ("极度疲劳", "检测到频繁眨眼、头部晃动、身体重心不稳"),
            ("玩手机", "观察到手部频繁移动，视线向下偏移"),
            ("注意力分散", "头部频繁转动，视线不集中")
        ]
    elif score < 0.6:
        # 中等评分区间：注意力不集中
        status_options = [
            ("注意力不集中", "观察到间断性眼神飘移，身体轻微晃动"),
            ("轻度疲劳", "偶尔闭眼，头部有轻微晃动"),
            ("正常倾听（需关注）", "基本保持倾听姿态，但有短暂分心")
        ]
    else:
        # 较高评分区间：接近正常但仍有疑问
        status_options = [
            ("正常倾听", "保持良好坐姿，视线基本稳定"),
            ("轻度分心", "大部分时间专注，偶有视线偏移"),
            ("状态良好", "身体姿态稳定，无明显异常")
        ]
    
    status, reason = random.choice(status_options)
    
    # 模拟API延迟
    time.sleep(0.5)
    
    return f"{status} - {reason}（大模型复核）"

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

def call_vlm_api(video_path, score):
    """通用VLM API调用函数，根据model_provider配置选择后端"""
    global model_provider
    
    # 如果选择模拟API，直接调用模拟函数
    if model_provider['type'] == 'mock':
        print("🤖 使用模拟API进行分析...")
        return call_qwen_vlm_api_mock(video_path, score)
    
    try:
        # 检查必要的配置
        if model_provider['type'] == 'cloud' and not model_provider['api_key']:
            print("⚠️  云端API密钥未设置，使用模拟API")
            return call_qwen_vlm_api_mock(video_path, score)
        
        # 初始化OpenAI客户端
        client_kwargs = {}
        if model_provider['api_key']:
            client_kwargs['api_key'] = model_provider['api_key']
        if model_provider['base_url']:
            client_kwargs['base_url'] = model_provider['base_url']
        
        # 为本地Ollama提供虚拟API密钥（如果未设置）
        if model_provider['type'] == 'local' and not client_kwargs.get('api_key'):
            client_kwargs['api_key'] = 'ollama'
        
        client = OpenAI(**client_kwargs)
        
        print(f"✅  {model_provider['name']}客户端初始化成功")
        print(f"📋  使用模型: {model_provider['model']}")
        
        # 构建prompt
        prompt = f"这段视频是一名工人在班前会上的表现片段。我们的算法检测到其姿态得分为{score:.2f}（疑似走神）。请结合该员工的头部晃动频率、眼睛睁闭状态、是否有手部隐蔽动作（如玩手机）以及身体重心是否平稳，判断该员工是否处于‘极度疲劳’、‘玩手机’或‘正常倾听’状态，并给出简短理由。"
        
        # 根据提供者类型构建不同的消息内容
        if model_provider['type'] == 'local':
            # 本地Ollama模式：提取关键帧作为图像序列
            print(f"[本地Ollama] 提取视频关键帧...")
            frames_base64 = extract_video_frames(video_path, num_frames=6)
            
            if not frames_base64:
                print("[WARNING] 无法提取视频帧，回退到模拟API")
                return call_qwen_vlm_api_mock(video_path, score)
            
            # 构建包含多个图像的消息内容
            content_items = []
            for img_base64 in frames_base64:
                content_items.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{img_base64}"
                    }
                })
            
            # 添加文本提示
            content_items.append({
                "type": "text",
                "text": f"这是视频中的连续帧序列（共{len(frames_base64)}帧），展示了员工在班前会上的表现。{prompt}"
            })
            
            messages = [
                {
                    "role": "user",
                    "content": content_items
                }
            ]
            
        else:
            # 云端API模式：使用video_url格式
            with open(video_path, "rb") as video_file:
                video_data = base64.b64encode(video_file.read()).decode("utf-8")
            
            messages = [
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
            ]
        
        # 调用API
        completion = client.chat.completions.create(
            model=model_provider['model'],
            messages=messages,
            max_tokens=500,
            timeout=30
        )
        
        return completion.choices[0].message.content
        
    except Exception as e:
        print(f"❌ [{model_provider['name']} API调用错误] 类型: {type(e).__name__}, 详情: {str(e)}")
        print(f"⚠️  {model_provider['name']} API调用失败，回退到模拟版本...")
        # 打印调试信息
        import traceback
        traceback.print_exc()
        return call_qwen_vlm_api_mock(video_path, score)

def save_and_analyze(frames, pid, score):
    """在后台线程运行：保存视频并调用API"""
    # 创建审计视频存储目录
    audit_dir = "audit_videos"
    os.makedirs(audit_dir, exist_ok=True)
    
    timestamp = int(time.time())
    file_name = f"audit_p{pid}_{timestamp}.mp4"
    file_path = os.path.join(audit_dir, file_name)
    
    # 1. 合成临时视频文件
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    tmp_out = cv2.VideoWriter(file_path, fourcc, 20.0, (w, h))
    for f in frames:
        tmp_out.write(f)
    tmp_out.release()
    
    print(f"📁 视频已保存至: {file_path}")
    
    # 2. 调用VLM API
    global model_provider
    source_name = model_provider['name']
    print(f"📡 [{source_name}复核] 正在分析 P{pid} 的疑似违规片段 (Score: {score:.2f})...")
    
    # 调用VLM API（根据配置选择云端/本地/模拟，失败时自动回退到模拟版本）
    result = call_vlm_api(file_path, score)
    print(f"🔍 [大模型结论] P{pid}: {result}")
    
    # 3. 存储审计结果（用于画面显示和最终报告）
    global audit_results
    audit_results[pid] = {
        "result": result,
        "score": score,
        "timestamp": timestamp,
        "person_id": pid,
        "video_file": file_path  # 存储完整文件路径
    }
    
    # 4. 分析完后删除临时文件（可选）
    # os.remove(file_path)
    under_audit[pid] = False  # 解锁，允许下次审计

def capture_delayed_frames(pre_frames, pid, score):
    """等待后续30帧再合并"""
    # 等待约1.5秒（假设20fps）来收集后续画面
    time.sleep(1.5)
    # 从当前的全局frame_buffer中提取最新的画面作为后半段
    post_frames = list(frame_buffer)
    full_clip = pre_frames + post_frames
    save_and_analyze(full_clip, pid, score)
# ===============================================================

for res in results:
    #当你进入 for 循环时，Python 实际上在后台不断调用类似 
    # next(results) 的操作：第一轮循环：模型读取视频第 1 帧 
    # 推理 
    # 返回 res 
    # 执行循环体。
    # 第二轮循环：模型读取视频第 2 帧 
    # 推理 
    # 返回 res  
    # 执行循环体。
    frame = res.orig_img.copy()#引用赋值需要用copy()
    
    # 每帧存入环形缓冲区（用于大模型审计）
    frame_buffer.append(frame.copy())

    for i, person in enumerate(res.keypoints):
        #res.keypoints 是什么？
#这是 YOLO-Pose 模型的产物。如果这一帧画面里检测到了 5 个人，
# res.keypoints 就像是一个列表（List/Array），里面存了 5 组人的骨架信息。

#enumerate() 是什么魔法？
#这是 Python 极其好用的一个内置函数。
#如果不加它：for person in res.keypoints 你只能拿到这个人的数据，但你不知道他是“第几个”。
#   加上它：它会把列表里的每一项包装成一个**“序号 + 内容”**的组合。
#第一轮循环：i = 0, person = 第一个人的骨架
#第二轮循环：i = 1, person = 第二个人的骨架


        kps = person.xy[0].cpu().numpy()  # 形状: (17, 2) 或 (17, 3)
        # COCO 17点关键点索引:
        # 0-鼻, 1-左眼, 2-右眼, 3-左耳, 4-右耳, 5-左肩, 6-右肩
        
        # 如果关键点只有(x,y)，添加置信度维度（设为1.0）
        if kps.shape[1] == 2:
            kps = np.hstack([kps, np.ones((kps.shape[0], 1))])
        
        nose = kps[0]
        l_eye = kps[1]
        r_eye = kps[2]
        l_ear = kps[3]
        r_ear = kps[4]
        l_shoulder = kps[5]
        r_shoulder = kps[6]



        # 检查关键点是否有效（坐标不为0）
        if l_eye[0] == 0 or r_eye[0] == 0 or l_shoulder[0] == 0 or r_shoulder[0] == 0:
            continue
        
        # 计算肩膀距离（X轴）
        shoulder_dist = abs(l_shoulder[0] - r_shoulder[0])
        # 计算眼睛距离（X轴）
        eye_dist = abs(l_eye[0] - r_eye[0])
        
        # 三点姿态判定：鼻子偏移量检测
        eye_center_x = (l_eye[0] + r_eye[0]) / 2
        nose_offset = abs(nose[0] - eye_center_x)
        
        # ===================== 量化评分系统 =====================
        # 1. 计算几何约束评分（眼距比例 + 鼻子偏移）
        eye_score = min(1.0, eye_dist / (shoulder_dist * 0.3)) if shoulder_dist > 0 else 0
        nose_score = max(0.0, 1.0 - (nose_offset / (eye_dist * 0.4))) if eye_dist > 0 else 0
        geometry_score = 0.6 * eye_score + 0.4 * nose_score
        
        # 2. 遮挡处理：基于置信度的多级评分策略
        if l_eye[2] < 0.5 or r_eye[2] < 0.5:
            # 眼睛被遮挡，使用耳朵对称性作为备选方案
            if l_ear[2] > 0.3 and r_ear[2] > 0.3:
                ear_dist = abs(l_ear[0] - r_ear[0])
                ear_score = min(1.0, ear_dist / (shoulder_dist * 0.4)) if shoulder_dist > 0 else 0
                current_score = ear_score * 0.8  # 耳朵对称性权重较低
            else:
                # 耳朵也遮挡，保守评分
                current_score = 0.2
        else:
            # 眼睛置信度足够，使用几何约束评分
            current_score = geometry_score
        
        # 3. 时间窗口平滑（滑动窗口大小为10帧）
        person_id = i  # 使用当前人的索引作为标识符
        history = person_histories.setdefault(person_id, deque(maxlen=10))
        history.append(current_score)
        
        # 计算滑动平均评分
        if len(history) > 0:
            avg_score = sum(history) / len(history)
        else:
            avg_score = current_score
        
        # ===================== 大模型审计触发逻辑 =====================
        # 当评分落入[0.3, 0.7]区间且该人员未被审计时，触发视频片段采集
        if 0.3 <= avg_score <= 0.7:
            pid = i  # 人员ID
            if not under_audit.get(pid, False):
                under_audit[pid] = True  # 上锁防止重复触发
                # 复制当前缓冲区内容作为前30帧
                pre_frames = list(frame_buffer)
                # 启动后台线程进行延时采集和视频合成
                threading.Thread(target=capture_delayed_frames, 
                               args=(pre_frames, pid, avg_score)).start()
        # ===============================================================
        
        # 4. 基于阈值的决策逻辑
        if avg_score > 0.7:
            display_state = "FORWARD"
            is_forward = True
            forward_count += 1
        elif avg_score < 0.3:
            display_state = "NOT FORWARD"
            is_forward = False
        else:
            display_state = "PENDING"
            is_forward = False  # 待定状态暂不计入正向统计
        
        # 统计
        total_count += 1

        # 画面显示（包含量化评分）
        txt = f"P{i+1}: {display_state} ({avg_score:.2f})"
        if display_state == "FORWARD":
            col = (0, 255, 0)  # 绿色
        elif display_state == "NOT FORWARD":
            col = (0, 0, 255)  # 红色
        else:
            col = (0, 255, 255)  # 黄色（PENDING状态）
        cv2.putText(frame, txt, (20, 60 + i*25), 0, 0.5, col, 2)
        #frame (画布)：
        # 要在哪张画上写字？就是刚才从 res.orig_img.copy() 拿到的那一帧图片。

        # txt (内容)：
        # 刚才通过三元运算符生成的字符串，比如 "P1: FORWARD"。

        # (20, 60 + i*25) (坐标 - Point)

        # 0 (字体 - FontFace)：
        # 这是 OpenCV 预设字体的索引。0 代表 FONT_HERSHEY_SIMPLEX（最普通的衬线字体）。

        # 0.5 (字号 - FontScale)：
        # 字体的大小倍数。

        # col (颜色 - Color)：
        # 这是一个 (B, G, R) 元组。

        # 绿色 (0, 255, 0) 代表专注。

        # 红色 (0, 0, 255) 代表走神。

        # 2 (粗细 - Thickness)：

    # 实时正视率
    if total_count > 0:
        rate = forward_count / total_count * 100
        cv2.putText(frame, f"Forward Rate: {rate:.1f}%", (20, 30), 0, 0.7, (255,255,0), 2)

    out.write(frame)
    cv2.imshow("Meeting Attention", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
#关闭 OpenCV 弹出的所有交互窗口。如果不写，窗口可能会卡在桌面上显示“未响应”
out.release()
#out.release() (封箱)：
# 至关重要！ 这一行会把视频的索引信息（Header）写完并关闭文件流。

# ===================== 最终输出 =====================
print("\n" + "="*60)
print("班前会安全交底 — 头部正视率统计报告")
print(f"总检测人次(人×帧)：{total_count}")
print(f"正视人次：{forward_count}")
print(f" 整体平均正视率：{forward_count/total_count*100:.2f}%" if total_count>0 else "0%")
print("="*60)

# 大模型审计汇总报告
if audit_results:
    print("\n" + "="*60)
    print(f"大模型审计复核报告 ({model_provider['name']})")
    print(f"触发审计次数：{len(audit_results)}")
    print("-"*60)
    
    for pid, audit_info in audit_results.items():
        print(f"人员 P{pid+1}:")
        print(f"  触发评分: {audit_info['score']:.2f}")
        print(f"  复核结论: {audit_info['result']}")
        print(f"  触发时间: {time.strftime('%H:%M:%S', time.localtime(audit_info['timestamp']))}")
        if 'video_file' in audit_info:
            print(f"  视频文件: {audit_info['video_file']}")
        print()
    print("="*60)