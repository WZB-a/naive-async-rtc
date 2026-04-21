"""
OpenPI Pi0.5 实时 Chunking 推理服务器配置文件 (Real-Time Chunking)

Real-Time Chunking 算法说明：
  传统推理：每次推理完成后才开始执行，机器人会在等待推理时停止。
  RTC 推理：维护一个 "carry chunk"（上一帧剩余动作），推理结束后返回的执行序列由
            旧 chunk 的前 inference_delay 步 + 新 chunk 的后续步组成：
              execute_chunk = rtc_chunk[0:inference_delay] + new_chunk[inference_delay:execute_horizon]
            这样，即使推理延迟 inference_delay 步，执行序列也是连续且一致的。

参数说明：
  INFERENCE_DELAY：推理期间机器人会执行多少步旧 chunk（等于推理延迟对应的步数）
  EXECUTE_HORIZON：每轮 cycle 执行多少步（通常 >= inference_delay）
  AUTO_MEASURE_DELAY：是否根据实际推理时间自动计算 inference_delay
"""

# =============================================================================
# 服务器配置
# =============================================================================
SERVER_IP = "0.0.0.0"
SERVER_PORT = 8007                 # 与原 pi05 server 不同端口，避免冲突

# =============================================================================
# 模型配置 (OpenPI)
# =============================================================================
CONFIG_NAME = "pi05_stack_bowls_lora"
#CONFIG_NAME = "pi05_assembly_things_lora"
#CONFIG_NAME = "pi05_place_phone_lora"

CHECKPOINT_DIR = "/home/yinmenghao/code/openpi/checkpoints/stack_bowls_lora_0208/pi05_stack_bowls_lora/stack_bowls_lora_v2/29999"
DEVICE = "cuda"

TASK_PROMPT = "Stack three bowls together"

NUM_IMAGES = 2
ACTION_DIM = 7                     # [x, y, z, ax, ay, az, gripper]

# =============================================================================
# Real-Time Chunking 参数
# =============================================================================
# 推理延迟步数：推理期间 robot 会执行的旧 chunk 步数
# 例：INFERENCE_FREQ=10Hz，推理耗时 200ms → INFERENCE_DELAY=2
# 设为 0 等价于禁用 RTC（与原 server 行为相同）
INFERENCE_DELAY = 2

# 每轮执行步数（execute_horizon）
# 建议: execute_horizon = inference_delay + (chunk_size - inference_delay) 的有效部分
# 例：INFERENCE_DELAY=2, EXECUTE_HORIZON=5 → 执行2步旧+3步新
EXECUTE_HORIZON = 5

# 是否根据实际推理时间动态调整 inference_delay
# True：每轮自动测量，避免固定值与实际不符；False：使用上面固定的 INFERENCE_DELAY
AUTO_MEASURE_DELAY = False

# 推理控制频率（用于 auto measure delay 计算 step_period）
INFERENCE_FREQ = 10.0              # Hz

# OpenPI model 输出的完整 action horizon（模型配置决定）
ACTION_HORIZON = 10                # pi05 默认输出 10 步

# =============================================================================
# 动作放大 & 安全限制
# =============================================================================
ACTION_AMPLIFY_POS = 1.0
ACTION_AMPLIFY_ROT = 1.0

ENABLE_ACTION_LIMIT = False

MAX_POS_DELTA_PER_STEP = 0.05
MAX_ROT_DELTA_PER_STEP = 0.08

MAX_POS_ACCELERATION = 0.005
MAX_ROT_ACCELERATION = 0.01

SMOOTH_START_STEPS = 5

# EMA 平滑：应用于 execute_chunk 内部（跨 chunk 边界平滑由 RTC carry 自然实现）
ACTION_SMOOTHING_ALPHA = 0.1       # RTC 模式下建议比原版小一些

GRIPPER_CHUNK_CONSISTENCY = False
GRIPPER_THRESHOLD = 0.5

SAFE_WORKSPACE = {
    'x': [0.2, 0.85],
    'y': [-0.5, 0.5],
    'z': [0.02, 0.65],
}

# =============================================================================
# 通信配置
# =============================================================================
SOCKET_TIMEOUT = 5.0
BUFFER_SIZE = 40960
ENCODING = 'utf-8'
MAX_CLIENTS = 1

# =============================================================================
# 日志配置
# =============================================================================
VERBOSE = True
