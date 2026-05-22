from Train import train_ppo
import torch
import gc

def run_local_test():
    print("[PM] 4GB VRAM 한계 테스트: PPO 훈련 엔진 1사이클 가동")
    try:
        # Train.py의 루프를 임시로 1번만 돌게끔 수정하여 테스트 (또는 내부 파라미터 조정)
        train_ppo() 
        print("✅ 훈련 엔진 가동 성공: OOM 에러 발생 안 함.")
    except Exception as e:
        print(f"❌ 훈련 중 치명적 에러 발생: {e}")
    finally:
        torch.cuda.empty_cache()
        gc.collect()

if __name__ == "__main__":
    run_local_test()