# Battery Drainer

Windows PC의 CPU / 메모리 / GPU를 풀로드하여 배터리를 빠르게 방전시키는 GUI 도구입니다.  
배터리 잔량, 소모 속도, 완전 방전까지 남은 예상 시간을 실시간으로 표시합니다.

## 화면

```
╔══════════════════════════════════════════╗
║  🔋 Battery Drainer                      ║
╠══════════════════════════════════════════╣
║  배터리 잔량      87.3 %                 ║
║  [████████████████████░░░░░░]            ║
║  소모 속도        0.412 %/분             ║
║  완전 방전까지    3h 31m 44s             ║
║  전원 상태        방전 중                ║
╠══════════════════════════════════════════╣
║  CPU    99.8%  [██████████████████████]  ║
║  메모리  81.2%  [████████████████████░░] ║
║  GPU    DirectML (AMD)                   ║
║  경과   4m 32s                           ║
╠══════════════════════════════════════════╣
║  [▶ 방전 시작]  [⏹ 멈추기]  [✕ 종료]   ║
╚══════════════════════════════════════════╝
```

## 설치 및 실행

### 방법 1 — 릴리스 exe 다운로드 (설치 불필요)

[Releases](https://github.com/genishs/battery-drainer/releases) 페이지에서 `BatteryDrainer.exe` 를 받아 바로 실행합니다.

> exe 빌드에는 GPU 로드가 포함되지 않습니다. GPU 방전까지 원하면 방법 2를 사용하세요.

### 방법 2 — Python으로 직접 실행 (GPU 포함)

**요구사항**: Python 3.11 이상

```bash
git clone https://github.com/genishs/battery-drainer.git
cd battery-drainer
pip install -r requirements.txt
python drainer.py
```

#### GPU 지원

| GPU 종류 | 필요 패키지 |
|----------|------------|
| AMD / Intel (Windows) | `torch-directml` (requirements.txt 포함) |
| NVIDIA CUDA | `pip install torch --index-url https://download.pytorch.org/whl/cu121` |

## 사용법

1. **전원 어댑터를 분리**합니다 (배터리 모드에서만 소모 속도/예상 시간이 계산됩니다)
2. 프로그램을 실행합니다
3. **▶ 방전 시작** 버튼을 클릭합니다
   - CPU 전체 코어 100% 점유
   - 가용 메모리의 80% 점유 (지속 기록으로 페이지아웃 방지)
   - GPU DirectML / CUDA 행렬 연산 루프
4. 약 10~20초 후 배터리 소모 속도와 완전 방전 예상 시간이 표시됩니다
5. **⏹ 멈추기** — 부하를 중단하고 모니터링만 유지합니다
6. **✕ 종료** — 모든 워커를 정리하고 종료합니다

## Windows exe 빌드 (직접 빌드)

```bash
pip install pyinstaller
python build.py
# dist/BatteryDrainer.exe 생성
```

## 주의사항

- 발열이 심하게 발생합니다. 장시간 사용 시 환기에 주의하세요.
- 메모리를 80% 점유하므로 다른 프로그램이 느려질 수 있습니다.
- **멈추기** 또는 **종료** 버튼으로 정상 종료하세요. 강제 종료 시 워커 프로세스가 남을 수 있습니다.

## 버전 이력

| 버전 | 내용 |
|------|------|
| v0.2.0 | GPU subprocess 격리, 메모리 keeper 스레드, UI 프리징 해결 |
| v0.1.0 | 최초 릴리스 — tkinter GUI, CPU/메모리/GPU 방전, 배터리 모니터링 |
