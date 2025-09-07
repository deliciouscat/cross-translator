#!/usr/bin/env python3
"""
Diffusion 방식 다국어 번역 모델 데모 실행 스크립트
Stable Diffusion과 유사한 denoising process로 번역 생성
"""

import subprocess
import sys
import torch

def run_diffusion_demo():
    """Diffusion 방식으로 다국어 번역 모델 실행"""
    
    print("=== Diffusion 방식 다국어 번역 모델 데모 ===")
    print("🎯 Target model: kakaobank/kf-deberta-base (고정)")
    print("🔄 Source models: 언어별 자동 switching")
    print("⚡ Generation: Diffusion denoising process")
    print()
    
    # 디바이스 확인
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"💻 Device: {device}")
    
    # 데모 실행 명령어
    cmd = [
        sys.executable, "main_multilingual.py",
        "--demo",
        "--num_epochs", "3",
        "--batch_size", "2", 
        "--learning_rate", "5e-4",
        "--samples_per_lang", "3",
        "--device", device
    ]
    
    print(f"📝 실행 명령어: {' '.join(cmd)}")
    print()
    print("🚀 Diffusion denoising process:")
    print("   1. 랜덤 토큰으로 초기화 (noise)")
    print("   2. Cross-attention으로 source 조건 적용")
    print("   3. 여러 denoising 스텝을 통한 점진적 개선")
    print("   4. 최종 번역 결과 출력")
    print()
    
    # 실행
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"❌ 실행 중 오류 발생: {e}")
    except KeyboardInterrupt:
        print("\n⏹️  사용자에 의해 중단됨")

def run_inference_demo():
    """추론 전용 Diffusion 데모"""
    
    print("=== Diffusion 추론 전용 데모 ===")
    print("🔮 Denoising steps: 8")
    print("🌡️  Temperature: 0.8")
    print()
    
    cmd = [
        sys.executable, "main_multilingual.py",
        "--demo",
        "--inference_only", 
        "--test_samples", "3"
    ]
    
    print(f"📝 실행 명령어: {' '.join(cmd)}")
    print()
    
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"❌ 실행 중 오류 발생: {e}")

def explain_diffusion():
    """Diffusion process 설명"""
    print("🧠 Diffusion Process 설명:")
    print()
    print("1️⃣  Noise Initialization:")
    print("   - 타겟 시퀀스를 랜덤 토큰으로 초기화")
    print("   - [CLS], [SEP] 토큰은 고정")
    print()
    print("2️⃣  Iterative Denoising:")
    print("   - 여러 denoising 스텝 반복")
    print("   - 각 스텝에서 noise level 정보 추가")
    print("   - Cross-attention으로 source 조건 적용")
    print()
    print("3️⃣  Progressive Refinement:")
    print("   - 초기: 높은 temperature로 탐색적 샘플링")
    print("   - 점진적으로 temperature 감소")
    print("   - 최종: greedy selection으로 확정")
    print()
    print("4️⃣  Architecture:")
    print("   - U-Net style decoder blocks")
    print("   - Cross-attention for source conditioning")
    print("   - Timestep embedding (noise level)")
    print()

if __name__ == "__main__":
    if len(sys.argv) > 1:
        if sys.argv[1] == "inference":
            run_inference_demo()
        elif sys.argv[1] == "explain":
            explain_diffusion()
        else:
            print("사용법: python run_diffusion_demo.py [inference|explain]")
    else:
        run_diffusion_demo()