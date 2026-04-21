#!/usr/bin/env python3
"""
OpenPI Pi0.5 实时 Chunking 推理服务器 (Real-Time Chunking)

基于 inference_server_openpi_pi05.py，将推理改为 real-time chunking 形式。

Real-Time Chunking 算法 (参考 real-time-chunking-kinetix/src/model.py)：
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 传统推理                                                             │
  │   recv_obs → [等待推理 T_infer] → send chunk[0:N] → [执行 N 步]   │
  │   机器人在等待推理期间 **停止** 或使用前一帧末尾动作重复             │
  │                                                                      │
  │ Real-Time Chunking                                                   │
  │   每轮维护 rtc_chunk（上一帧的 carry chunk）                         │
  │   recv_obs → [推理，耗时 ≈ inference_delay 步] → 混合旧+新 chunk   │
  │   execute_chunk = rtc_chunk[0:D] + new_chunk[D:H]                   │
  │     D = inference_delay  H = execute_horizon                         │
  │   → send execute_chunk[0:H] → [执行 H 步]                          │
  │                                                                      │
  │   rtc_chunk 更新：new_chunk[H:] + zeros 补齐到 action_horizon       │
  └─────────────────────────────────────────────────────────────────────┘

与原版区别：
  1. 每轮返回 execute_horizon 步而非 TARGET_CHUNK_SIZE 步
  2. 返回的 execute_chunk 前 inference_delay 步来自上一帧的 carry chunk，
     保证跨帧连续性（即使推理有延迟也不会出现 "跳步"）
  3. 新增 AUTO_MEASURE_DELAY 模式：根据实际推理时间动态计算 inference_delay

使用示例：
  CUDA_VISIBLE_DEVICES=4 /home/yinmenghao/code/openpi/.venv/bin/python \\
      /home/yinmenghao/code/openpi/realworld_deploy/server/inference_server_openpi_pi05_rtc.py

  CUDA_VISIBLE_DEVICES=3 /home/yinmenghao/code/openpi/.venv/bin/python \\
      /home/yinmenghao/code/openpi/realworld_deploy/server/inference_server_openpi_pi05_rtc.py \\
      --checkpoint_dir /path/to/checkpoint \\
      --config_name pi05_stack_bowls_lora \\
      --prompt "stack the bowls" \\
      --inference_delay 2 \\
      --execute_horizon 5 \\
      --port 8007
"""

import socket
import json
import numpy as np
import cv2
import base64
import time
import os
import sys
from pathlib import Path
from datetime import datetime

# =============================================================================
# 路径设置
# =============================================================================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from server_config_openpi_pi05_rtc import (
    SERVER_IP, SERVER_PORT, CONFIG_NAME, CHECKPOINT_DIR, DEVICE,
    NUM_IMAGES, ACTION_DIM, TASK_PROMPT,
    INFERENCE_FREQ, ACTION_HORIZON,
    INFERENCE_DELAY, EXECUTE_HORIZON, AUTO_MEASURE_DELAY,
    ACTION_AMPLIFY_POS, ACTION_AMPLIFY_ROT,
    ENABLE_ACTION_LIMIT, MAX_POS_DELTA_PER_STEP, MAX_ROT_DELTA_PER_STEP,
    MAX_POS_ACCELERATION, MAX_ROT_ACCELERATION,
    SMOOTH_START_STEPS, ACTION_SMOOTHING_ALPHA, SAFE_WORKSPACE,
    GRIPPER_CHUNK_CONSISTENCY, GRIPPER_THRESHOLD,
    SOCKET_TIMEOUT, BUFFER_SIZE, ENCODING, MAX_CLIENTS, VERBOSE,
)

from scipy.spatial.transform import Rotation as R


# =============================================================================
# 坐标转换工具函数 (与原版相同)
# =============================================================================

def quaternion_xyzw_to_axisangle(quat_xyzw):
    r = R.from_quat(quat_xyzw)
    return r.as_rotvec()


def canonicalize_quaternion_xyzw(quat_xyzw, prev_quat_xyzw=None):
    q = np.asarray(quat_xyzw, dtype=np.float32).copy()
    norm = np.linalg.norm(q)
    if norm < 1e-8:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    q /= norm

    if prev_quat_xyzw is not None:
        prev = np.asarray(prev_quat_xyzw, dtype=np.float32)
        prev_norm = np.linalg.norm(prev)
        if prev_norm > 1e-8:
            prev = prev / prev_norm
            if float(np.dot(q, prev)) < 0.0:
                q = -q
            return q

    if q[3] < 0:
        q = -q
    return q


_TRAIN_ROTVEC_MEAN = np.array([1.88379622, -0.88216197, -0.15260544], dtype=np.float32)


def canonicalize_axisangle_equivalent(axisangle, prev_axisangle=None):
    v = np.asarray(axisangle, dtype=np.float32)
    theta = float(np.linalg.norm(v))
    if theta < 1e-8:
        return v

    u = v / theta
    v_equiv = (-(2.0 * np.pi - theta) * u).astype(np.float32)

    if prev_axisangle is None:
        ref = _TRAIN_ROTVEC_MEAN
    else:
        ref = np.asarray(prev_axisangle, dtype=np.float32)

    d_main = np.linalg.norm(v - ref)
    d_equiv = np.linalg.norm(v_equiv - ref)
    return v_equiv if d_equiv < d_main else v


def axisangle_to_quaternion_xyzw(axisangle):
    r = R.from_rotvec(axisangle)
    return r.as_quat()


def pose8_xyzw_to_state7_axisangle(pose8_xyzw, verbose=False, prev_quat_xyzw=None, prev_axisangle=None):
    pos = pose8_xyzw[:3]
    quat_xyzw = pose8_xyzw[3:7]
    gripper = pose8_xyzw[7]

    quat_xyzw = canonicalize_quaternion_xyzw(quat_xyzw, prev_quat_xyzw=prev_quat_xyzw)
    axisangle = quaternion_xyzw_to_axisangle(quat_xyzw)
    axisangle = canonicalize_axisangle_equivalent(axisangle, prev_axisangle=prev_axisangle)

    state7 = np.concatenate([pos, axisangle, [gripper]]).astype(np.float32)

    if verbose:
        angle_deg = np.degrees(np.linalg.norm(axisangle))
        print(f"  四元数 XYZW: [{quat_xyzw[0]:.4f}, {quat_xyzw[1]:.4f}, {quat_xyzw[2]:.4f}, {quat_xyzw[3]:.4f}]")
        print(f"  轴角: [{axisangle[0]:.4f}, {axisangle[1]:.4f}, {axisangle[2]:.4f}] (角度: {angle_deg:.1f}°)")

    return state7


def action7_axisangle_to_pose8_xyzw(action7_aa):
    pos = action7_aa[:3]
    axisangle = action7_aa[3:6]
    gripper = action7_aa[6]
    quat_xyzw = axisangle_to_quaternion_xyzw(axisangle)
    return np.concatenate([pos, quat_xyzw, [gripper]]).astype(np.float32)


# =============================================================================
# VLA-Lab 集成（可选）
# =============================================================================
try:
    import vlalab
    VLALAB_AVAILABLE = os.environ.get("VLALAB_DISABLED", "").lower() not in ("1", "true", "yes")
except ImportError:
    VLALAB_AVAILABLE = False
    vlalab = None


# =============================================================================
# Real-Time Chunking 推理服务器
# =============================================================================

class OpenPiPi05RTCInferenceServer:
    """
    OpenPI Pi0.5 Real-Time Chunking 推理服务器

    核心 RTC 逻辑：
      每轮维护 rtc_chunk（上一帧推理结果的 "carry"）。
      推理结束后构造 execute_chunk：
        execute_chunk = rtc_chunk[0:D] + new_chunk[D:H]
      其中 D = inference_delay，H = execute_horizon。
      然后更新 rtc_chunk = new_chunk[H:] + zeros 补到 action_horizon。
    """

    def __init__(
        self,
        config_name: str = CONFIG_NAME,
        checkpoint_dir: str = CHECKPOINT_DIR,
        device: str = DEVICE,
        task_prompt: str = TASK_PROMPT,
        inference_freq: float = INFERENCE_FREQ,
        inference_delay: int = INFERENCE_DELAY,
        execute_horizon: int = EXECUTE_HORIZON,
        auto_measure_delay: bool = AUTO_MEASURE_DELAY,
        server_ip: str = SERVER_IP,
        server_port: int = SERVER_PORT,
        max_clients: int = MAX_CLIENTS,
        verbose: bool = VERBOSE,
    ):
        self.config_name = config_name
        self.checkpoint_dir = checkpoint_dir
        self.device = device
        self.task_prompt = task_prompt
        self.inference_freq = inference_freq
        self.inference_delay = inference_delay
        self.execute_horizon = execute_horizon
        self.auto_measure_delay = auto_measure_delay
        self.server_ip = server_ip
        self.server_port = server_port
        self.max_clients = max_clients
        self.verbose = verbose

        assert execute_horizon >= inference_delay, (
            f"execute_horizon ({execute_horizon}) must be >= inference_delay ({inference_delay})"
        )
        assert execute_horizon <= ACTION_HORIZON, (
            f"execute_horizon ({execute_horizon}) must be <= ACTION_HORIZON ({ACTION_HORIZON})"
        )

        self.policy = None
        self.running = False

        # Episode 状态
        self.episode_start_time = None
        self.last_recv_timestamp = None
        self.last_sent_quat = None
        self.last_obs_quat = None
        self.last_obs_axisangle = None
        self.skipped_obs_count = 0
        self.episode_step_count = 0
        self._view_mapping_logged = False

        # =====================================================================
        # Real-Time Chunking 状态
        # rtc_chunk: 上一帧推理结果的 carry chunk，shape=[ACTION_HORIZON, 7]（轴角格式）
        #   - 第 0..D-1 步：下一轮推理期间要执行的 committed actions
        #   - 第 D..H-1 步：（已执行/消耗）
        #   - 第 H.. 步：已移位的新 chunk 尾部
        # rtc_is_first_inference: 首次推理不做混合
        # =====================================================================
        self.rtc_chunk = None              # np.ndarray [ACTION_HORIZON, ACTION_DIM]
        self.rtc_is_first_inference = True
        self.current_inference_delay = inference_delay  # 可被 auto_measure 更新

        # 动作安全限制状态（EMA 平滑用，与 RTC carry 分开）
        self.smooth_prev_chunk = None

        # 轨迹记录
        self.inference_log = {
            'meta': {
                'config_name': config_name,
                'checkpoint_dir': str(checkpoint_dir),
                'model_type': 'openpi_pi05_rtc',
                'action_format': '7D_axis_angle',
                'rtc': {
                    'inference_delay': inference_delay,
                    'execute_horizon': execute_horizon,
                    'auto_measure_delay': auto_measure_delay,
                    'action_horizon': ACTION_HORIZON,
                },
                'start_time': time.strftime("%Y-%m-%d %H:%M:%S")
            },
            'steps': []
        }

        # VLA-Lab 日志
        self.vlalab_run = None
        self._current_images_b64 = {}

        # 时间记录
        self.time_recordings_dir = Path(__file__).parent / "time_recordings"
        self.time_recordings_dir.mkdir(parents=True, exist_ok=True)
        self.inference_count = 0
        self.time_records = []
        self.time_record_filename = f"time_recordings_rtc_{datetime.now().strftime('%m%d_%H%M')}.json"

        if VLALAB_AVAILABLE:
            ckpt_name = Path(checkpoint_dir).name[:20]
            openpi_root = Path(__file__).parent.parent.parent
            vlalab_dir = openpi_root / "vlalab_runs"
            try:
                vlalab_dir.mkdir(parents=True, exist_ok=True)
                self.vlalab_run = vlalab.init(
                    project=f"openpi_pi05_rtc_{ckpt_name}",
                    config={
                        "model": "openpi_pi05_rtc",
                        "config_name": config_name,
                        "checkpoint_dir": str(checkpoint_dir),
                        "task_prompt": task_prompt,
                        "inference_delay": inference_delay,
                        "execute_horizon": execute_horizon,
                    },
                    dir=str(vlalab_dir),
                )
                print(f"[RTC Server] VLA-Lab 已启用，日志目录: {vlalab_dir}")
            except Exception as e:
                self.vlalab_run = None
                print(f"[RTC Server] VLA-Lab 初始化失败，已禁用: {e}")
        else:
            if vlalab is None:
                print("[RTC Server] VLA-Lab 未安装，跳过日志记录")
            else:
                print("[RTC Server] VLA-Lab 已被环境变量 VLALAB_DISABLED 禁用")

        print("[RTC Server] 初始化...")
        print(f"[RTC Server] 模式: Real-Time Chunking")
        print(f"[RTC Server]   inference_delay = {inference_delay} 步")
        print(f"[RTC Server]   execute_horizon = {execute_horizon} 步")
        print(f"[RTC Server]   auto_measure_delay = {auto_measure_delay}")
        print(f"[RTC Server]   action_horizon (模型输出) = {ACTION_HORIZON} 步")
        print(f"[RTC Server] 训练配置: {config_name}")
        print(f"[RTC Server] Checkpoint: {checkpoint_dir}")
        print(f"[RTC Server] 动作格式: 7D 轴角 [x, y, z, ax, ay, az, gripper]")

        self._load_policy()

    # =========================================================================
    # 模型加载 & 预热
    # =========================================================================

    def _load_policy(self):
        from openpi.training import config as _config
        from openpi.policies import policy_config

        print(f"[RTC Server] 加载训练配置: {self.config_name}")
        train_config = _config.get_config(self.config_name)

        print(f"[RTC Server] 加载策略 (checkpoint: {self.checkpoint_dir})...")
        self.policy = policy_config.create_trained_policy(
            train_config,
            self.checkpoint_dir,
            default_prompt=self.task_prompt,
        )
        print("[RTC Server] ✓ 策略加载成功")
        self._warmup()

    def _warmup(self):
        print("[RTC Server] 预热模型...")
        dummy_obs = {
            "observation/front_image": np.zeros((224, 224, 3), dtype=np.uint8),
            "observation/wrist_image": np.zeros((224, 224, 3), dtype=np.uint8),
            "observation/state": np.array([0.55, -0.05, 0.4, 0.0, 0.15, -1.0, 1.0], dtype=np.float32),
            "prompt": self.task_prompt,
        }
        try:
            result = self.policy.infer(dummy_obs)
            actions = result["actions"]
            print(f"[RTC Server] ✓ 预热完成 (output shape: {actions.shape})")
        except Exception as e:
            print(f"[RTC Server] 预热失败: {e}")
            import traceback
            traceback.print_exc()

    # =========================================================================
    # Real-Time Chunking 核心逻辑
    # =========================================================================

    def _rtc_blend(self, new_chunk: np.ndarray) -> np.ndarray:
        """
        Real-Time Chunking 混合逻辑。

        参考 eval_flow.py (real-time-chunking-kinetix)：
          action_chunk_to_execute = concat(old_chunk[:D], new_chunk[D:H])
          next_carry = concat(new_chunk[H:], zeros)

        Args:
            new_chunk: 本轮推理输出，shape=[ACTION_HORIZON, ACTION_DIM]，轴角格式

        Returns:
            execute_chunk: 本轮应执行的动作，shape=[execute_horizon, ACTION_DIM]
        """
        D = self.current_inference_delay
        H = self.execute_horizon
        action_dim = new_chunk.shape[-1]

        if self.rtc_is_first_inference or self.rtc_chunk is None or D == 0:
            # 首次推理：直接取新 chunk 的前 H 步
            execute_chunk = new_chunk[:H].copy()
            self.rtc_is_first_inference = False
        else:
            # 正常 RTC：前 D 步来自旧 carry chunk，后 H-D 步来自新 chunk
            old_prefix = self.rtc_chunk[:D]        # [D, action_dim]，已 committed
            new_suffix = new_chunk[D:H]            # [H-D, action_dim]，新计划
            execute_chunk = np.concatenate([old_prefix, new_suffix], axis=0)  # [H, action_dim]

        # 更新 carry chunk：新 chunk 跳过已执行的 H 步，剩余部分对齐到 action_horizon
        remaining = new_chunk[H:]                  # [ACTION_HORIZON-H, action_dim]
        pad_len = ACTION_HORIZON - len(remaining)
        if pad_len > 0:
            pad = np.zeros((pad_len, action_dim), dtype=np.float32)
            self.rtc_chunk = np.concatenate([remaining, pad], axis=0)
        else:
            self.rtc_chunk = remaining[:ACTION_HORIZON].copy()

        return execute_chunk

    # =========================================================================
    # 动作安全限制 & 平滑（与原版相同逻辑，作用于 execute_chunk）
    # =========================================================================

    def _limit_and_smooth_action(self, action: np.ndarray, current_state: np.ndarray) -> np.ndarray:
        action = action.copy()

        if not ENABLE_ACTION_LIMIT:
            return action

        n_steps = len(action)

        # 1. 工作空间硬限制
        if SAFE_WORKSPACE:
            action[:, 0] = np.clip(action[:, 0], SAFE_WORKSPACE['x'][0], SAFE_WORKSPACE['x'][1])
            action[:, 1] = np.clip(action[:, 1], SAFE_WORKSPACE['y'][0], SAFE_WORKSPACE['y'][1])
            action[:, 2] = np.clip(action[:, 2], SAFE_WORKSPACE['z'][0], SAFE_WORKSPACE['z'][1])

        # 2. 缓启动
        pos_limit = MAX_POS_DELTA_PER_STEP if MAX_POS_DELTA_PER_STEP else 1e9
        rot_limit = MAX_ROT_DELTA_PER_STEP if MAX_ROT_DELTA_PER_STEP else 1e9

        if SMOOTH_START_STEPS > 0 and self.episode_step_count < SMOOTH_START_STEPS:
            scale = 0.1 + (self.episode_step_count / SMOOTH_START_STEPS) * 0.9
            pos_limit *= scale
            rot_limit *= scale
            if self.verbose and self.episode_step_count < 5:
                print(f"[SmoothStart] Step {self.episode_step_count}: scale={scale:.2f}, "
                      f"max_pos={pos_limit*100:.2f}cm, max_rot={np.degrees(rot_limit):.1f}°")

        # 3. 逐步速度 + 加速度限制
        ref_pos = current_state[:3].copy()
        ref_rot = current_state[3:6].copy()
        prev_pos_vel = np.zeros(3)
        prev_rot_vel = np.zeros(3)

        for i in range(n_steps):
            pos_delta = action[i, :3] - ref_pos
            pos_speed = np.linalg.norm(pos_delta)
            if pos_speed > pos_limit:
                pos_delta = pos_delta * (pos_limit / pos_speed)
            if MAX_POS_ACCELERATION and MAX_POS_ACCELERATION > 0:
                acc = pos_delta - prev_pos_vel
                acc_norm = np.linalg.norm(acc)
                if acc_norm > MAX_POS_ACCELERATION:
                    acc = acc * (MAX_POS_ACCELERATION / acc_norm)
                    pos_delta = prev_pos_vel + acc
                    vel_norm = np.linalg.norm(pos_delta)
                    if vel_norm > pos_limit:
                        pos_delta = pos_delta * (pos_limit / vel_norm)
            action[i, :3] = ref_pos + pos_delta
            prev_pos_vel = pos_delta.copy()
            ref_pos = action[i, :3].copy()

            rot_delta = action[i, 3:6] - ref_rot
            rot_speed = np.linalg.norm(rot_delta)
            if rot_speed > rot_limit:
                rot_delta = rot_delta * (rot_limit / rot_speed)
            if MAX_ROT_ACCELERATION and MAX_ROT_ACCELERATION > 0:
                rot_acc = rot_delta - prev_rot_vel
                rot_acc_norm = np.linalg.norm(rot_acc)
                if rot_acc_norm > MAX_ROT_ACCELERATION:
                    rot_acc = rot_acc * (MAX_ROT_ACCELERATION / rot_acc_norm)
                    rot_delta = prev_rot_vel + rot_acc
                    vel_norm = np.linalg.norm(rot_delta)
                    if vel_norm > rot_limit:
                        rot_delta = rot_delta * (rot_limit / vel_norm)
            action[i, 3:6] = ref_rot + rot_delta
            prev_rot_vel = rot_delta.copy()
            ref_rot = action[i, 3:6].copy()

        # 4. EMA 平滑（跨 cycle 边界）
        alpha = ACTION_SMOOTHING_ALPHA
        if alpha > 0 and self.smooth_prev_chunk is not None:
            prev = self.smooth_prev_chunk
            action[0, :6] = alpha * prev[0, :6] + (1 - alpha) * action[0, :6]
            for i in range(1, min(n_steps, 3)):
                decay = alpha * (0.5 ** i)
                if i < len(prev):
                    action[i, :6] = decay * prev[i, :6] + (1 - decay) * action[i, :6]

        self.smooth_prev_chunk = action.copy()
        return action

    # =========================================================================
    # Server 主循环
    # =========================================================================

    def start(self):
        try:
            server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server_socket.bind((self.server_ip, self.server_port))
            server_socket.listen(self.max_clients)

            print(f"[RTC Server] ✓ 监听 {self.server_ip}:{self.server_port}")
            print(f"[RTC Server] 任务指令: {self.task_prompt}")
            self.running = True

            while self.running:
                try:
                    client_socket, client_addr = server_socket.accept()
                    print(f"[RTC Server] 客户端连接: {client_addr}")
                    self._handle_client(client_socket, client_addr)
                except KeyboardInterrupt:
                    break
                except Exception as e:
                    print(f"[RTC Server] 错误: {e}")

            server_socket.close()
            self._save_inference_log()
            self._save_all_time_records()

        except Exception as e:
            print(f"[RTC Server] 启动失败: {e}")
            import traceback
            traceback.print_exc()

    def _handle_client(self, client_socket: socket.socket, client_addr: tuple):
        try:
            client_socket.settimeout(SOCKET_TIMEOUT)
            buffer = b''

            while self.running:
                try:
                    data = client_socket.recv(BUFFER_SIZE)
                    if not data:
                        break
                    buffer += data
                    msgs = []
                    while b'\n' in buffer:
                        line, buffer = buffer.split(b'\n', 1)
                        msg = line.decode(ENCODING).strip()
                        if msg:
                            msgs.append(msg)

                    if not msgs:
                        continue

                    recv_timestamp = time.time()
                    latest_obs_msg = None
                    skipped = 0
                    for msg in msgs:
                        try:
                            parsed = json.loads(msg)
                        except Exception:
                            continue
                        if parsed.get('type') == 'reset':
                            self._process_message(client_socket, msg, recv_timestamp)
                        elif parsed.get('type') == 'observation':
                            latest_obs_msg = msg
                            skipped += 1

                    if latest_obs_msg is not None:
                        if skipped > 1:
                            self.skipped_obs_count += (skipped - 1)
                            if self.verbose:
                                print(f"[RTC Server] 丢弃 {skipped - 1} 个旧观测 (累计 {self.skipped_obs_count})")
                        self._process_message(client_socket, latest_obs_msg, recv_timestamp)

                except socket.timeout:
                    continue
                except Exception as e:
                    print(f"[RTC Server] 接收错误: {e}")
                    break
            client_socket.close()
        except Exception as e:
            print(f"[RTC Server] 客户端错误: {e}")

    def _process_message(self, client_socket: socket.socket, message: str, recv_timestamp: float):
        try:
            data = json.loads(message)

            if data.get('type') == 'reset':
                # 重置 episode 及 RTC 状态
                self.episode_start_time = time.time()
                self.last_recv_timestamp = None
                self.last_sent_quat = None
                self.last_obs_quat = None
                self.last_obs_axisangle = None
                self.skipped_obs_count = 0
                self.episode_step_count = 0
                self._view_mapping_logged = False
                # 重置 RTC 状态
                self.rtc_chunk = None
                self.rtc_is_first_inference = True
                self.current_inference_delay = self.inference_delay
                self.smooth_prev_chunk = None

                response = {'type': 'reset_ack'}
                client_socket.sendall((json.dumps(response) + '\n').encode(ENCODING))
                if self.verbose:
                    print("[RTC Server] ✓ Episode 重置（RTC carry chunk 已清除）")

            elif data.get('type') == 'observation':
                process_start_time = time.time()
                self._current_images_b64 = {}

                images_b64 = data.get('images', [])
                poses_list = data.get('poses', [])
                grippers_list = data.get('grippers', [])
                client_timestamps = data.get('timestamps', [])
                client_send_timestamp = data.get('send_timestamp')

                self.last_recv_timestamp = recv_timestamp

                # =============================================================
                # 图像解码与视角排序（与原版相同）
                # =============================================================
                desired_keys = ["front_view", "wrist_view"]
                view_aliases = {
                    "front": "front_view",
                    "front_cam": "front_view",
                    "front_camera": "front_view",
                    "wrist": "wrist_view",
                    "wrist_cam": "wrist_view",
                    "wrist_camera": "wrist_view",
                    "ego_view": "wrist_view",
                }

                images = []

                if isinstance(images_b64, dict):
                    selected_images_b64 = {}
                    if self.verbose and not self._view_mapping_logged:
                        print(f"[RTC Server] 视角映射: {list(images_b64.keys())} → 模型顺序: {desired_keys}")
                        self._view_mapping_logged = True

                    for key in desired_keys:
                        img_b64 = None
                        if key in images_b64:
                            img_b64 = images_b64[key]
                        else:
                            for alias, canonical in view_aliases.items():
                                if canonical == key and alias in images_b64:
                                    img_b64 = images_b64[alias]
                                    break

                        if isinstance(img_b64, list) and len(img_b64) > 0:
                            img_b64 = img_b64[-1]

                        if img_b64 is None:
                            print(f"[警告] 缺少视角 {key}，无法完成推理")
                            return

                        selected_images_b64[key] = img_b64
                        img_data = base64.b64decode(img_b64)
                        img_array = np.frombuffer(img_data, dtype=np.uint8)
                        image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                        images.append(image)
                    self._current_images_b64 = selected_images_b64
                else:
                    selected_images_b64 = {}
                    if len(images_b64) > NUM_IMAGES:
                        images_b64 = images_b64[-NUM_IMAGES:]
                    for idx, img_b64 in enumerate(images_b64):
                        if idx >= NUM_IMAGES:
                            break
                        selected_images_b64[f"camera_{idx}"] = img_b64
                        img_data = base64.b64decode(img_b64)
                        img_array = np.frombuffer(img_data, dtype=np.uint8)
                        image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                        images.append(image)
                    self._current_images_b64 = selected_images_b64

                # =============================================================
                # State 转换：8D 四元数 XYZW → 7D 轴角
                # =============================================================
                poses = np.array(poses_list, dtype=np.float32)
                grippers = np.array(grippers_list, dtype=np.float32)

                last_pose7 = poses[-1]
                last_gripper1 = grippers[-1]

                if isinstance(last_gripper1, np.ndarray):
                    last_gripper1 = last_gripper1.flatten()
                    if last_gripper1.size == 0:
                        last_gripper1 = np.array([1.0], dtype=np.float32)
                    elif last_gripper1.size > 1:
                        last_gripper1 = last_gripper1[:1]
                else:
                    last_gripper1 = np.array([last_gripper1], dtype=np.float32)

                pose8_xyzw = np.concatenate([last_pose7, last_gripper1]).astype(np.float32)
                state7_aa = pose8_xyzw_to_state7_axisangle(
                    pose8_xyzw,
                    verbose=(self.verbose and self.episode_step_count == 0),
                    prev_quat_xyzw=self.last_obs_quat,
                    prev_axisangle=self.last_obs_axisangle,
                )
                self.last_obs_quat = canonicalize_quaternion_xyzw(pose8_xyzw[3:7], prev_quat_xyzw=self.last_obs_quat)
                self.last_obs_axisangle = state7_aa[3:6].copy()

                # =============================================================
                # 构建 OpenPI 观测字典并推理
                # =============================================================
                obs = {
                    "observation/front_image": images[0],
                    "observation/wrist_image": images[1],
                    "observation/state": state7_aa,
                    "prompt": self.task_prompt,
                }

                infer_start_time = time.time()
                result = self.policy.infer(obs)
                infer_end_time = time.time()

                # new_chunk_7d: 模型原始输出，shape=[action_horizon, 7]，轴角格式（已做 AbsoluteActions 转换）
                new_chunk_7d = result["actions"].copy()

                # 确保 new_chunk 长度 >= ACTION_HORIZON（截断）
                if len(new_chunk_7d) > ACTION_HORIZON:
                    new_chunk_7d = new_chunk_7d[:ACTION_HORIZON]

                # =============================================================
                # AUTO_MEASURE_DELAY: 根据实际推理时间动态更新 inference_delay
                # =============================================================
                if self.auto_measure_delay:
                    actual_infer_time = infer_end_time - infer_start_time
                    step_period = 1.0 / self.inference_freq
                    measured_delay = int(round(actual_infer_time / step_period))
                    measured_delay = max(0, min(measured_delay, self.execute_horizon - 1))
                    if measured_delay != self.current_inference_delay:
                        if self.verbose:
                            print(f"[RTC] 自动更新 inference_delay: {self.current_inference_delay} → {measured_delay} "
                                  f"(推理耗时 {actual_infer_time*1000:.1f}ms)")
                        self.current_inference_delay = measured_delay

                # =============================================================
                # 动作放大（与原版相同，作用于 new_chunk）
                # =============================================================
                if ACTION_AMPLIFY_POS != 1.0 or ACTION_AMPLIFY_ROT != 1.0:
                    for i in range(len(new_chunk_7d)):
                        if ACTION_AMPLIFY_POS != 1.0:
                            delta_pos = new_chunk_7d[i, :3] - state7_aa[:3]
                            new_chunk_7d[i, :3] = state7_aa[:3] + delta_pos * ACTION_AMPLIFY_POS
                        if ACTION_AMPLIFY_ROT != 1.0:
                            delta_rot = new_chunk_7d[i, 3:6] - state7_aa[3:6]
                            new_chunk_7d[i, 3:6] = state7_aa[3:6] + delta_rot * ACTION_AMPLIFY_ROT

                # =============================================================
                # Real-Time Chunking 混合
                # execute_chunk_7d: shape=[execute_horizon, 7]
                # =============================================================
                execute_chunk_7d = self._rtc_blend(new_chunk_7d)

                if self.verbose and self.episode_step_count == 0:
                    print(f"[RTC Debug] 首帧推理，直接使用 new_chunk[0:{self.execute_horizon}]")
                    print(f"  execute_chunk shape: {execute_chunk_7d.shape}")
                elif self.verbose and self.episode_step_count <= 3:
                    print(f"[RTC Debug] Step {self.episode_step_count}: "
                          f"D={self.current_inference_delay}, H={self.execute_horizon}, "
                          f"execute_chunk shape={execute_chunk_7d.shape}")

                # =============================================================
                # 动作安全限制 + EMA 平滑
                # =============================================================
                execute_chunk_7d = self._limit_and_smooth_action(execute_chunk_7d, state7_aa)

                # =============================================================
                # 夹爪 chunk 一致性保持
                # =============================================================
                if GRIPPER_CHUNK_CONSISTENCY and len(execute_chunk_7d) > 0:
                    grippers_arr = execute_chunk_7d[:, 6]
                    binary = (grippers_arr < GRIPPER_THRESHOLD).astype(int)
                    first_state = binary[0]
                    new_state_count = 0
                    for idx in range(len(binary)):
                        if binary[idx] != first_state:
                            new_state_count += 1
                        else:
                            if new_state_count > 0:
                                break
                    min_switch = len(execute_chunk_7d) // 2
                    if 0 < new_state_count < min_switch:
                        execute_chunk_7d[:, 6] = execute_chunk_7d[0, 6]
                        if self.verbose:
                            print(f"[GripperConsistency] 新状态连续数 {new_state_count} < {min_switch}，统一为首值")

                execute_chunk_7d_raw = execute_chunk_7d.copy()

                # =============================================================
                # 转换回 8D 四元数格式 (XYZW)
                # =============================================================
                execute_chunk_8d = []
                prev_quat = None

                for i in range(len(execute_chunk_7d)):
                    pose8 = action7_axisangle_to_pose8_xyzw(execute_chunk_7d[i])
                    curr_quat = pose8[3:7]
                    if prev_quat is not None:
                        if np.dot(prev_quat, curr_quat) < 0:
                            pose8[3:7] = -curr_quat
                            curr_quat = -curr_quat
                    execute_chunk_8d.append(pose8)
                    prev_quat = curr_quat

                execute_chunk_8d = np.array(execute_chunk_8d)

                # 第一帧与当前 state 同半球
                if len(execute_chunk_8d) > 0:
                    current_quat = axisangle_to_quaternion_xyzw(state7_aa[3:6])
                    first_action_quat = execute_chunk_8d[0, 3:7]
                    if np.dot(current_quat, first_action_quat) < 0:
                        execute_chunk_8d[:, 3:7] = -execute_chunk_8d[:, 3:7]

                # 与上一次发送的末帧同半球
                if len(execute_chunk_8d) > 0 and self.last_sent_quat is not None:
                    first_q = execute_chunk_8d[0, 3:7]
                    if np.dot(self.last_sent_quat, first_q) < 0:
                        execute_chunk_8d[:, 3:7] = -execute_chunk_8d[:, 3:7]

                if len(execute_chunk_8d) > 0:
                    self.last_sent_quat = execute_chunk_8d[-1, 3:7].copy()

                # =============================================================
                # 发送响应
                # =============================================================
                response = {
                    'type': 'action_sequence',
                    'actions': execute_chunk_8d.tolist(),
                    'rtc_info': {
                        'inference_delay': int(self.current_inference_delay),
                        'execute_horizon': int(self.execute_horizon),
                        'is_first': bool(self.episode_step_count == 0),
                    }
                }
                msg = json.dumps(response) + '\n'
                client_socket.sendall(msg.encode(ENCODING))

                send_timestamp = time.time()
                inference_duration_ms = (send_timestamp - recv_timestamp) * 1000

                # 时间记录
                self._save_time_recording(
                    recv_timestamp=recv_timestamp,
                    send_timestamp=send_timestamp,
                    inference_duration_ms=inference_duration_ms,
                    task_prompt=self.task_prompt,
                    step_count=self.episode_step_count,
                )

                if self.verbose:
                    infer_time = (infer_end_time - infer_start_time) * 1000
                    total_time = (send_timestamp - process_start_time) * 1000
                    print(f"[RTC Server] Step {self.episode_step_count}: "
                          f"推理 {infer_time:.1f}ms | 总计 {total_time:.1f}ms | "
                          f"D={self.current_inference_delay} H={self.execute_horizon} | "
                          f"execute_chunk {execute_chunk_7d.shape}")

                # 日志记录
                transport_latency_ms = (recv_timestamp - client_send_timestamp) * 1000 if client_send_timestamp else None
                total_latency_ms = (send_timestamp - client_send_timestamp) * 1000 if client_send_timestamp else None
                current_step = {
                    'step': len(self.inference_log['steps']),
                    'timing': {
                        'client_send': float(client_send_timestamp) if client_send_timestamp else None,
                        'server_recv': float(recv_timestamp),
                        'infer_start': float(infer_start_time),
                        'infer_end': float(infer_end_time),
                        'send_timestamp': float(send_timestamp),
                        'inference_latency_ms': float((infer_end_time - infer_start_time) * 1000),
                        'transport_latency_ms': float(transport_latency_ms) if transport_latency_ms is not None else None,
                        'total_latency_ms': float(total_latency_ms) if total_latency_ms is not None else None,
                    },
                    'rtc': {
                        'inference_delay_used': int(self.current_inference_delay),
                        'execute_horizon': int(self.execute_horizon),
                        'is_first_inference': bool(self.episode_step_count == 0),
                    },
                    'input': {
                        'state7_axisangle': state7_aa.tolist(),
                        'prompt': self.task_prompt,
                        'obs_timestamps': client_timestamps,
                        'client_send_timestamp': client_send_timestamp,
                    },
                    'action': {
                        'new_chunk_7d_raw': new_chunk_7d.tolist(),
                        'execute_chunk_7d': execute_chunk_7d_raw.tolist(),
                        'execute_chunk_8d': execute_chunk_8d.tolist(),
                    }
                }
                self.inference_log['steps'].append(current_step)
                self.episode_step_count += 1

                # VLA-Lab 日志
                if self.vlalab_run is not None:
                    images_dict = self._current_images_b64 if self._current_images_b64 else None
                    step_idx = len(self.inference_log['steps']) - 1
                    vlalab.log({
                        "state": state7_aa.tolist(),
                        "action": execute_chunk_7d.tolist(),
                        "images": images_dict,
                        "inference_latency_ms": (infer_end_time - infer_start_time) * 1000,
                        "transport_latency_ms": transport_latency_ms,
                        "total_latency_ms": total_latency_ms,
                        "rtc_inference_delay": self.current_inference_delay,
                    }, step=step_idx)

        except Exception as e:
            print(f"[RTC Server] 处理错误: {e}")
            import traceback
            traceback.print_exc()

    # =========================================================================
    # 日志保存
    # =========================================================================

    def _save_inference_log(self):
        try:
            log_dir = Path(__file__).parent / "log"
            log_dir.mkdir(exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_file = log_dir / f"inference_log_openpi_pi05_rtc_{timestamp}.json"
            with open(log_file, 'w') as f:
                json.dump(self.inference_log, f, indent=2)
            print(f"[RTC Server] 日志已保存: {log_file}")
            if self.vlalab_run is not None:
                vlalab.finish()
        except Exception as e:
            print(f"[错误] 保存日志失败: {e}")

    def _save_time_recording(self, recv_timestamp, send_timestamp, inference_duration_ms, task_prompt, step_count):
        try:
            self.inference_count += 1
            self.time_records.append({
                "inference_id": self.inference_count,
                "timestamp": {
                    "receive_observation": float(recv_timestamp),
                    "send_command": float(send_timestamp),
                    "receive_observation_iso": datetime.fromtimestamp(recv_timestamp).isoformat(),
                    "send_command_iso": datetime.fromtimestamp(send_timestamp).isoformat(),
                },
                "inference_duration_ms": float(inference_duration_ms),
                "task_prompt": task_prompt,
                "episode_step": step_count,
                "rtc_inference_delay": int(self.current_inference_delay),
            })
        except Exception as e:
            print(f"[错误] 记录时间失败: {e}")

    def _save_all_time_records(self):
        try:
            if not self.time_records:
                print("[时间记录] 无记录可保存")
                return
            filepath = self.time_recordings_dir / self.time_record_filename
            durations = [r["inference_duration_ms"] for r in self.time_records]
            full_record = {
                "inference_records": self.time_records,
                "summary": {"inference_duration_ms": durations}
            }
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(full_record, f, indent=2, ensure_ascii=False)
            print(f"[时间记录] 已保存: {filepath.name}，共 {len(self.time_records)} 条记录")
        except Exception as e:
            print(f"[错误] 保存时间记录失败: {e}")


# =============================================================================
# 入口
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='OpenPI Pi0.5 Real-Time Chunking 推理服务器')
    parser.add_argument('--checkpoint_dir', type=str, default=CHECKPOINT_DIR)
    parser.add_argument('--config_name', type=str, default=CONFIG_NAME)
    parser.add_argument('--device', type=str, default=DEVICE)
    parser.add_argument('--port', type=int, default=SERVER_PORT)
    parser.add_argument('--prompt', type=str, default=TASK_PROMPT)
    parser.add_argument('--inference_delay', type=int, default=INFERENCE_DELAY,
                        help='推理延迟步数（推理期间 robot 执行的旧 chunk 步数）')
    parser.add_argument('--execute_horizon', type=int, default=EXECUTE_HORIZON,
                        help='每轮执行步数（>= inference_delay）')
    parser.add_argument('--auto_measure_delay', action='store_true', default=AUTO_MEASURE_DELAY,
                        help='根据实际推理时间自动计算 inference_delay')
    args = parser.parse_args()

    server = OpenPiPi05RTCInferenceServer(
        config_name=args.config_name,
        checkpoint_dir=args.checkpoint_dir,
        device=args.device,
        server_port=args.port,
        task_prompt=args.prompt,
        inference_delay=args.inference_delay,
        execute_horizon=args.execute_horizon,
        auto_measure_delay=args.auto_measure_delay,
    )
    server.start()
