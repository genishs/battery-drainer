"""
PyInstaller 빌드 스크립트
실행: python build.py
출력: dist/BatteryDrainer.exe
"""
import subprocess
import sys

cmd = [
    sys.executable, "-m", "PyInstaller",
    "--onefile",           # 단일 exe
    "--windowed",          # 콘솔 창 숨김 (GUI 전용)
    "--name", "BatteryDrainer",
    "--icon", "NONE",
    # DirectML / torch 숨겨진 임포트 명시
    "--hidden-import", "torch_directml",
    "--hidden-import", "psutil",
    "--hidden-import", "numpy",
    "drainer.py",
]

print("빌드 시작...")
print(" ".join(cmd))
result = subprocess.run(cmd)
if result.returncode == 0:
    print("\n완료! → dist/BatteryDrainer.exe")
else:
    print("\n빌드 실패. 위 에러를 확인하세요.")
    sys.exit(1)
