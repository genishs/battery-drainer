"""
Battery Drainer GUI
- CPU / Memory / GPU 풀로드로 배터리를 빠르게 방전
- 배터리 잔량, 소모 속도, 완전 방전 예상 시간 표시
"""
import sys
import time
import threading
import multiprocessing
import ctypes
from collections import deque
import tkinter as tk
from tkinter import ttk, font

import psutil
import numpy as np

# ── GPU 탐지 (main 프로세스 전용) ─────────────────────────────────────────────
TORCH_CUDA = False
TORCH_DML  = False
_DML_DEVICE = None

# ── GPU 워커 (별도 프로세스) ──────────────────────────────────────────────────
def _gpu_worker_proc(stop_flag):
    """
    GPU 풀로드 전용 프로세스.
    고정 크기 텐서 풀을 순환하며 matmul — 값 발산 없이 지속 부하.
    """
    try:
        import torch
        import torch_directml
        device = torch_directml.device()

        # 텐서 풀: 서로 다른 쌍을 번갈아 써서 값 발산 방지
        N = 2048
        POOL = 6
        pool = [(torch.randn(N, N, device=device, dtype=torch.float32),
                 torch.randn(N, N, device=device, dtype=torch.float32))
                for _ in range(POOL)]

        i = 0
        while not stop_flag.value:
            # 다음 인덱스 텐서에 결과를 덮어써서 값 범위 유지
            a, b = pool[i % POOL]
            c, d = pool[(i + 1) % POOL]
            # 결과를 c 자리에 저장 (새 텐서 할당 없이 in-place 효과)
            pool[(i + 1) % POOL] = (torch.matmul(a, b), d)
            i += 1
            # 매 64회마다 정규화로 발산 방지
            if i % 64 == 0:
                pool = [(t[0] / (t[0].norm() + 1e-6), t[1] / (t[1].norm() + 1e-6))
                        for t in pool]
    except Exception:
        import traceback, sys
        traceback.print_exc(file=sys.stderr)


# ── GPU 렌더링 워커 (별도 프로세스) ──────────────────────────────────────────
_VERT_SHADER = """
#version 330
in vec2 in_vert;
void main() {
    gl_Position = vec4(in_vert, 0.0, 1.0);
}
"""

_FRAG_SHADER = """
#version 330
uniform float u_time;
uniform vec2  u_res;
out vec4 fragColor;

// ── SDF 헬퍼 ─────────────────────────────────────────────────────────────────
float sdSphere(vec3 p, float r) { return length(p) - r; }

float sdBox(vec3 p, vec3 b) {
    vec3 q = abs(p) - b;
    return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0);
}

float sdTorus(vec3 p, vec2 t) {
    vec2 q = vec2(length(p.xz) - t.x, p.y);
    return length(q) - t.y;
}

mat2 rot2(float a) { float c=cos(a),s=sin(a); return mat2(c,-s,s,c); }

// ── 씬: 반복 구조 + 회전 오브젝트들 ─────────────────────────────────────────
float map(vec3 p) {
    float t = u_time * 0.4;

    // 무한 반복 격자
    vec3 q = p;
    q.xz = mod(q.xz + 3.0, 6.0) - 3.0;

    float d = sdSphere(q, 0.7);
    d = min(d, sdBox(q - vec3(0.0, 1.5, 0.0), vec3(0.35)));

    // 중앙 큰 토러스 (회전)
    vec3 r = p;
    r.xz *= rot2(t);
    r.xy *= rot2(t * 0.7);
    d = min(d, sdTorus(r, vec2(2.5, 0.4)));

    // 위성 구체들
    for (int i = 0; i < 8; i++) {
        float a = float(i) * 0.7854 + t;
        vec3 sp = p - vec3(cos(a)*3.5, sin(float(i)*1.1)*1.2, sin(a)*3.5);
        d = min(d, sdSphere(sp, 0.3));
    }

    return d;
}

// ── 노멀 ─────────────────────────────────────────────────────────────────────
vec3 calcNormal(vec3 p) {
    vec2 e = vec2(0.001, 0.0);
    return normalize(vec3(
        map(p+e.xyy) - map(p-e.xyy),
        map(p+e.yxy) - map(p-e.yxy),
        map(p+e.yyx) - map(p-e.yyx)
    ));
}

// ── 앰비언트 오클루전 (GPU 부하용: 5샘플) ───────────────────────────────────
float calcAO(vec3 p, vec3 n) {
    float ao = 0.0;
    float sca = 1.0;
    for (int i = 1; i <= 5; i++) {
        float h = 0.01 + 0.15 * float(i) / 5.0;
        float d = map(p + h * n);
        ao += (h - d) * sca;
        sca *= 0.75;
    }
    return clamp(1.0 - 2.0 * ao, 0.0, 1.0);
}

// ── 소프트 섀도우 ────────────────────────────────────────────────────────────
float softShadow(vec3 ro, vec3 rd, float mint, float maxt, float k) {
    float res = 1.0;
    float t = mint;
    for (int i = 0; i < 32; i++) {
        float h = map(ro + rd * t);
        res = min(res, k * h / t);
        t += clamp(h, 0.01, 0.5);
        if (res < 0.001 || t > maxt) break;
    }
    return clamp(res, 0.0, 1.0);
}

// ── 레이마칭 (128 스텝) ───────────────────────────────────────────────────────
float rayMarch(vec3 ro, vec3 rd) {
    float t = 0.0;
    for (int i = 0; i < 128; i++) {
        float d = map(ro + rd * t);
        if (d < 0.0005) return t;
        t += d;
        if (t > 60.0) break;
    }
    return -1.0;
}

void main() {
    vec2 uv = (gl_FragCoord.xy - u_res * 0.5) / u_res.y;

    // 카메라 애니메이션
    float ct = u_time * 0.25;
    vec3 ro = vec3(cos(ct)*7.0, 2.5 + sin(ct*0.5)*1.5, sin(ct)*7.0);
    vec3 target = vec3(0.0);
    vec3 fw = normalize(target - ro);
    vec3 rt = normalize(cross(fw, vec3(0,1,0)));
    vec3 up = cross(rt, fw);
    vec3 rd = normalize(fw + uv.x*rt + uv.y*up);

    vec3 col = vec3(0.05, 0.05, 0.12);  // 배경

    float t = rayMarch(ro, rd);
    if (t > 0.0) {
        vec3 p  = ro + rd * t;
        vec3 n  = calcNormal(p);
        vec3 ld = normalize(vec3(1.0, 2.0, 1.5));

        float diff = max(dot(n, ld), 0.0);
        float spec = pow(max(dot(reflect(-ld, n), -rd), 0.0), 32.0);
        float ao   = calcAO(p, n);
        float sha  = softShadow(p, ld, 0.02, 20.0, 8.0);

        // 거리 기반 컬러
        vec3 baseCol = 0.5 + 0.5 * cos(vec3(0.0, 0.4, 0.8) + length(p) * 0.4 - u_time*0.3);
        col = baseCol * (0.15 + 0.85 * diff * sha) + spec * 0.5;
        col *= ao;

        // 안개
        col = mix(col, vec3(0.05, 0.05, 0.12), 1.0 - exp(-0.012 * t * t));
    }

    // 감마 보정
    col = pow(max(col, 0.0), vec3(0.4545));
    fragColor = vec4(col, 1.0);
}
"""


def _render_worker_proc(stop_flag):
    """moderngl + pygame으로 레이마칭 씬을 렌더링해 GPU 3D 파이프라인 포화."""
    try:
        import pygame
        import moderngl

        W, H = 1280, 720
        pygame.init()
        pygame.display.set_caption("Battery Drainer — GPU Render Load")
        pygame.display.set_mode((W, H), pygame.OPENGL | pygame.DOUBLEBUF)

        ctx = moderngl.create_context()
        prog = ctx.program(vertex_shader=_VERT_SHADER,
                           fragment_shader=_FRAG_SHADER)

        # 풀스크린 쿼드
        vbo = ctx.buffer(np.array([
            -1.0, -1.0,  1.0, -1.0,  -1.0,  1.0,
             1.0, -1.0,  1.0,  1.0,  -1.0,  1.0,
        ], dtype="f4"))
        vao = ctx.simple_vertex_array(prog, vbo, "in_vert")

        prog["u_res"].value = (W, H)
        t0 = time.time()

        clock = pygame.time.Clock()
        while not stop_flag.value:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    stop_flag.value = True

            prog["u_time"].value = time.time() - t0
            ctx.clear(0.0, 0.0, 0.0)
            vao.render()
            pygame.display.flip()
            clock.tick(0)  # 프레임 제한 없음 — GPU 최대 사용

        pygame.quit()
    except Exception:
        import traceback, sys
        traceback.print_exc(file=sys.stderr)


# ── CPU 워커 ──────────────────────────────────────────────────────────────────
def _cpu_worker(stop_flag):
    try:
        while not stop_flag.value:
            x = 0.0
            for _ in range(100_000):
                x += 1.23456789 ** 1.1
    except KeyboardInterrupt:
        pass


# ── 방전 엔진 ─────────────────────────────────────────────────────────────────
class DrainEngine:
    def __init__(self):
        self._cpu_procs: list[multiprocessing.Process] = []
        self._cpu_stop = None
        self._mem_array = None
        self._mem_keeper: threading.Thread | None = None
        self._gpu_proc: multiprocessing.Process | None = None
        self._gpu_stop_flag = None
        self._render_proc: multiprocessing.Process | None = None
        self._render_stop_flag = None
        self.running = False

    def start(self):
        if self.running:
            return
        self.running = True

        # CPU
        core_count = multiprocessing.cpu_count()
        self._cpu_stop = multiprocessing.Value(ctypes.c_bool, False)
        for _ in range(core_count):
            p = multiprocessing.Process(
                target=_cpu_worker, args=(self._cpu_stop,), daemon=True
            )
            p.start()
            self._cpu_procs.append(p)

        # 메모리: 가용의 80% 할당 후 keeper 스레드로 지속 기록
        available = psutil.virtual_memory().available
        size = int(available * 0.80) // 4
        try:
            self._mem_array = np.empty(size, dtype=np.float32)
            # 첫 터치: 물리 페이지 강제 할당
            chunk = 1024 * 1024  # 4MB 단위
            for i in range(0, size, chunk):
                self._mem_array[i:i + chunk] = np.random.random(
                    min(chunk, size - i)
                ).astype(np.float32)
        except MemoryError:
            self._mem_array = None

        if self._mem_array is not None:
            self._mem_keeper = threading.Thread(
                target=self._mem_keep_loop, daemon=True
            )
            self._mem_keeper.start()

        # GPU Compute: DirectML 행렬 연산 (Compute 부하)
        if TORCH_DML or TORCH_CUDA:
            self._gpu_stop_flag = multiprocessing.Value(ctypes.c_bool, False)
            self._gpu_proc = multiprocessing.Process(
                target=_gpu_worker_proc,
                args=(self._gpu_stop_flag,),
                daemon=True
            )
            self._gpu_proc.start()

        # GPU 3D: 레이마칭 렌더링 (3D 파이프라인 부하)
        self._render_stop_flag = multiprocessing.Value(ctypes.c_bool, False)
        self._render_proc = multiprocessing.Process(
            target=_render_worker_proc,
            args=(self._render_stop_flag,),
            daemon=True
        )
        self._render_proc.start()

    def stop(self):
        if not self.running:
            return
        self.running = False

        # CPU
        if self._cpu_stop:
            self._cpu_stop.value = True
        for p in self._cpu_procs:
            p.terminate()
            p.join(timeout=2)
        self._cpu_procs.clear()

        # 메모리
        self._mem_array = None

        # GPU Compute
        if self._gpu_stop_flag:
            self._gpu_stop_flag.value = True
        if self._gpu_proc and self._gpu_proc.is_alive():
            self._gpu_proc.terminate()
            self._gpu_proc.join(timeout=3)
        self._gpu_proc = None

        # GPU 3D 렌더링
        if self._render_stop_flag:
            self._render_stop_flag.value = True
        if self._render_proc and self._render_proc.is_alive():
            self._render_proc.terminate()
            self._render_proc.join(timeout=3)
        self._render_proc = None

    def _mem_keep_loop(self):
        """메모리가 OS에 의해 페이지아웃되지 않도록 지속적으로 랜덤 쓰기."""
        arr = self._mem_array
        size = len(arr)
        chunk = 1024 * 256  # 1MB 단위
        idx = 0
        while self.running and arr is self._mem_array:
            end = min(idx + chunk, size)
            arr[idx:end] = np.random.random(end - idx).astype(np.float32)
            idx = end if end < size else 0

    @property
    def gpu_label(self):
        render = "OpenGL 렌더링"
        if TORCH_CUDA:
            return f"CUDA + {render}"
        if TORCH_DML:
            return f"DirectML + {render}"
        return render


# ── 배터리 모니터 ─────────────────────────────────────────────────────────────
class BatteryMonitor:
    WINDOW = 120  # 초

    def __init__(self):
        self._history: deque[tuple[float, float]] = deque()
        self._lock = threading.Lock()

    def sample(self):
        bat = psutil.sensors_battery()
        if bat is None:
            return None
        now = time.time()
        with self._lock:
            self._history.append((now, bat.percent))
            while self._history and now - self._history[0][0] > self.WINDOW:
                self._history.popleft()
        return bat

    def drain_rate(self) -> float | None:
        """%/분 소모 속도 (방전 중일 때만 양수)"""
        with self._lock:
            if len(self._history) < 2:
                return None
            t0, p0 = self._history[0]
            t1, p1 = self._history[-1]
            elapsed = (t1 - t0) / 60
            if elapsed < 0.1:
                return None
            rate = (p0 - p1) / elapsed
            return rate if rate > 0 else None

    def remaining_minutes(self, current_pct: float) -> float | None:
        rate = self.drain_rate()
        if not rate:
            return None
        return current_pct / rate


# ── GUI ───────────────────────────────────────────────────────────────────────
class App(tk.Tk):
    REFRESH_MS = 2000

    def __init__(self):
        super().__init__()
        self.title("Battery Drainer")
        self.resizable(False, False)
        self.configure(bg="#1e1e2e")

        self._engine  = DrainEngine()
        self._monitor = BatteryMonitor()
        self._start_time: float | None = None

        self._build_ui()
        self._schedule_refresh()
        self.protocol("WM_DELETE_WINDOW", self._on_quit)

    # ── UI 구성 ───────────────────────────────────────────────────────────────
    def _build_ui(self):
        PAD = dict(padx=16, pady=8)
        BG  = "#1e1e2e"
        FG  = "#cdd6f4"
        ACC = "#89b4fa"   # 파란 강조
        RED = "#f38ba8"
        GRN = "#a6e3a1"
        YEL = "#f9e2af"

        title_f = font.Font(family="Segoe UI", size=16, weight="bold")
        label_f = font.Font(family="Segoe UI", size=10)
        val_f   = font.Font(family="Segoe UI", size=12, weight="bold")
        btn_f   = font.Font(family="Segoe UI", size=11, weight="bold")

        # ── 제목 ──────────────────────────────────────────────────────────────
        tk.Label(self, text="🔋 Battery Drainer", font=title_f,
                 bg=BG, fg=ACC).pack(pady=(18, 4))

        # ── 배터리 섹션 ───────────────────────────────────────────────────────
        bat_frame = tk.Frame(self, bg="#313244", bd=0)
        bat_frame.pack(fill="x", padx=20, pady=6)

        tk.Label(bat_frame, text="배터리 잔량", font=label_f,
                 bg="#313244", fg=FG).grid(row=0, column=0, sticky="w", **PAD)
        self._bat_pct_var = tk.StringVar(value="-- %")
        tk.Label(bat_frame, textvariable=self._bat_pct_var, font=val_f,
                 bg="#313244", fg=YEL, width=8).grid(row=0, column=1, sticky="e", **PAD)

        self._bat_bar = ttk.Progressbar(bat_frame, length=320,
                                        mode="determinate", maximum=100)
        self._bat_bar.grid(row=1, column=0, columnspan=2, padx=16, pady=(0, 4))
        self._style_bar("bat.Horizontal.TProgressbar", "#f9e2af")

        tk.Label(bat_frame, text="소모 속도", font=label_f,
                 bg="#313244", fg=FG).grid(row=2, column=0, sticky="w", **PAD)
        self._rate_var = tk.StringVar(value="측정 중...")
        tk.Label(bat_frame, textvariable=self._rate_var, font=val_f,
                 bg="#313244", fg=FG).grid(row=2, column=1, sticky="e", **PAD)

        tk.Label(bat_frame, text="완전 방전까지", font=label_f,
                 bg="#313244", fg=FG).grid(row=3, column=0, sticky="w", **PAD)
        self._remain_var = tk.StringVar(value="--")
        tk.Label(bat_frame, textvariable=self._remain_var, font=val_f,
                 bg="#313244", fg=RED).grid(row=3, column=1, sticky="e", **PAD)

        tk.Label(bat_frame, text="전원 상태", font=label_f,
                 bg="#313244", fg=FG).grid(row=4, column=0, sticky="w", **PAD)
        self._plugged_var = tk.StringVar(value="--")
        tk.Label(bat_frame, textvariable=self._plugged_var, font=val_f,
                 bg="#313244", fg=GRN).grid(row=4, column=1, sticky="e", **PAD)

        # ── 시스템 섹션 ───────────────────────────────────────────────────────
        sys_frame = tk.Frame(self, bg="#313244")
        sys_frame.pack(fill="x", padx=20, pady=6)

        for row, (label, attr, color) in enumerate([
            ("CPU",    "_cpu_bar",  "#89b4fa"),
            ("메모리", "_mem_bar",  "#cba6f7"),
        ]):
            tk.Label(sys_frame, text=label, font=label_f,
                     bg="#313244", fg=FG, width=6, anchor="w"
                     ).grid(row=row, column=0, padx=(16, 4), pady=6)
            bar = ttk.Progressbar(sys_frame, length=260,
                                  mode="determinate", maximum=100)
            bar.grid(row=row, column=1, padx=4, pady=6)
            self._style_bar(f"{attr}.Horizontal.TProgressbar", color)
            setattr(self, attr, bar)
            pct_var = tk.StringVar(value="0 %")
            tk.Label(sys_frame, textvariable=pct_var, font=label_f,
                     bg="#313244", fg=FG, width=6
                     ).grid(row=row, column=2, padx=(4, 16), pady=6)
            setattr(self, attr + "_var", pct_var)

        # GPU 행
        tk.Label(sys_frame, text="GPU", font=label_f,
                 bg="#313244", fg=FG, width=6, anchor="w"
                 ).grid(row=2, column=0, padx=(16, 4), pady=6)
        self._gpu_status_var = tk.StringVar(value=self._engine.gpu_label)
        tk.Label(sys_frame, textvariable=self._gpu_status_var, font=label_f,
                 bg="#313244", fg=ACC
                 ).grid(row=2, column=1, columnspan=2, sticky="w",
                        padx=4, pady=6)

        # 경과 시간
        tk.Label(sys_frame, text="경과", font=label_f,
                 bg="#313244", fg=FG, width=6, anchor="w"
                 ).grid(row=3, column=0, padx=(16, 4), pady=6)
        self._elapsed_var = tk.StringVar(value="--")
        tk.Label(sys_frame, textvariable=self._elapsed_var, font=label_f,
                 bg="#313244", fg=FG
                 ).grid(row=3, column=1, sticky="w", padx=4, pady=6)

        # ── 버튼 ──────────────────────────────────────────────────────────────
        btn_frame = tk.Frame(self, bg=BG)
        btn_frame.pack(pady=14)

        self._start_btn = tk.Button(
            btn_frame, text="▶  방전 시작", font=btn_f,
            bg="#a6e3a1", fg="#1e1e2e", activebackground="#89dceb",
            relief="flat", padx=20, pady=8, cursor="hand2",
            command=self._on_start
        )
        self._start_btn.grid(row=0, column=0, padx=8)

        self._stop_btn = tk.Button(
            btn_frame, text="⏹  멈추기", font=btn_f,
            bg="#45475a", fg="#cdd6f4", activebackground="#585b70",
            relief="flat", padx=20, pady=8, cursor="hand2",
            state="disabled", command=self._on_stop
        )
        self._stop_btn.grid(row=0, column=1, padx=8)

        tk.Button(
            btn_frame, text="✕  종료", font=btn_f,
            bg="#f38ba8", fg="#1e1e2e", activebackground="#eba0ac",
            relief="flat", padx=20, pady=8, cursor="hand2",
            command=self._on_quit
        ).grid(row=0, column=2, padx=8)

    def _style_bar(self, style_name: str, color: str):
        s = ttk.Style(self)
        s.theme_use("default")
        s.configure(style_name, troughcolor="#45475a",
                    background=color, thickness=14)

    # ── 이벤트 ────────────────────────────────────────────────────────────────
    def _on_start(self):
        # 버튼 즉시 비활성화 + 준비 중 표시
        self._start_btn.config(state="disabled", text="준비 중...")
        self._stop_btn.config(state="disabled")
        self._start_time = time.time()
        # 무거운 초기화를 백그라운드 스레드에서 실행 → UI 프리징 방지
        threading.Thread(target=self._start_engine, daemon=True).start()

    def _start_engine(self):
        self._engine.start()
        # 완료 후 UI 업데이트는 반드시 메인 스레드에서
        self.after(0, self._on_start_done)

    def _on_start_done(self):
        self._start_btn.config(text="▶  방전 시작")
        self._stop_btn.config(state="normal")

    def _on_stop(self):
        self._stop_btn.config(state="disabled", text="멈추는 중...")
        self._start_btn.config(state="disabled")
        threading.Thread(target=self._stop_engine, daemon=True).start()

    def _stop_engine(self):
        self._engine.stop()
        self.after(0, self._on_stop_done)

    def _on_stop_done(self):
        self._start_time = None
        self._stop_btn.config(text="⏹  멈추기")
        self._start_btn.config(state="normal")
        self._stop_btn.config(state="disabled")
        self._rate_var.set("측정 중...")
        self._remain_var.set("--")
        self._elapsed_var.set("--")

    def _on_quit(self):
        # 종료도 블로킹되지 않도록
        self._engine.stop()
        self.destroy()

    # ── 주기적 갱신 ───────────────────────────────────────────────────────────
    def _schedule_refresh(self):
        self._refresh()
        self.after(self.REFRESH_MS, self._schedule_refresh)

    def _refresh(self):
        # 배터리
        bat = self._monitor.sample()
        if bat:
            pct = bat.percent
            self._bat_pct_var.set(f"{pct:.1f} %")
            self._bat_bar["value"] = pct
            self._plugged_var.set("AC 연결" if bat.power_plugged else "방전 중")

            rate = self._monitor.drain_rate()
            if rate:
                self._rate_var.set(f"{rate:.3f} %/분")
                rem = self._monitor.remaining_minutes(pct)
                self._remain_var.set(_fmt(rem) if rem else "--")
            else:
                self._rate_var.set("측정 중..." if self._engine.running else "--")
                self._remain_var.set("--")
        else:
            self._bat_pct_var.set("정보 없음")
            self._plugged_var.set("--")

        # CPU / 메모리
        cpu = psutil.cpu_percent(interval=None)
        mem = psutil.virtual_memory().percent
        self._cpu_bar["value"] = cpu
        self._cpu_bar_var.set(f"{cpu:.0f} %")
        self._mem_bar["value"] = mem
        self._mem_bar_var.set(f"{mem:.0f} %")

        # 경과 시간
        if self._start_time:
            elapsed = (time.time() - self._start_time) / 60
            self._elapsed_var.set(_fmt(elapsed))


def _fmt(minutes: float) -> str:
    h = int(minutes) // 60
    m = int(minutes) % 60
    s = int((minutes - int(minutes)) * 60)
    if h:
        return f"{h}h {m:02d}m {s:02d}s"
    return f"{m}m {s:02d}s"


# ── 진입점 ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    multiprocessing.freeze_support()

    # GPU 탐지 (main 프로세스에서만)
    try:
        import torch as _t
        if _t.cuda.is_available():
            TORCH_CUDA = True
    except ImportError:
        pass

    if not TORCH_CUDA:
        try:
            import torch as _t
            import torch_directml as _dml
            TORCH_DML  = True
            _DML_DEVICE = _dml.device()
        except ImportError:
            pass

    app = App()
    app.mainloop()
