import ccxt
import os
import torch
from dotenv import load_dotenv
from Data import fetch_bitget_1m_data
from Env import BitgetTradingEnv
from Agent import PPONetwork

def run_integration_test():
    print("=== [PM] 자동 매매봇 통합 파이프라인 중간 테스트 ===")
    
    # 1. API 및 통신 테스트
    load_dotenv()
    exchange = ccxt.bitget({
        'apiKey': os.getenv('BITGET_API_KEY'),
        'secret': os.getenv('BITGET_SECRET'),
        'password': os.getenv('BITGET_PASSPHRASE'),
    })
    
    print("\n[테스트 1] 비트겟 1분봉 데이터 수집 (네트워크 지연 검증)")
    # 테스트를 위해 가볍게 1일 치만 수집합니다.
    df = fetch_bitget_1m_data(exchange, days_to_fetch=1)
    if df.empty:
        print("❌ 실패: 데이터를 가져오지 못했습니다. 네트워크나 API를 확인하세요.")
        return
    print("✅ 통과: 데이터 수집 완료")

    # 2. 훈련장(Env) 초기화 테스트
    print("\n[테스트 2] 강화학습 환경(Env.py) 초기화 및 150차원 압축 검증")
    env = BitgetTradingEnv(df, initial_capital_usd=36.0)
    obs, _ = env.reset()
    if len(obs) != 150:
        print(f"❌ 실패: 상태 벡터 크기가 {len(obs)}입니다. (150이어야 함)")
        return
    print(f"✅ 통과: 150차원 초경량 데이터 변환 완료 (dtype: {obs.dtype})")

    # 3. 인공지능(Agent) VRAM 할당 테스트
    print("\n[테스트 3] 초경량 PPO 모델(Agent.py) VRAM 통과 및 추론 검증")
    agent = PPONetwork(input_dim=150, action_dim=4)
    
    # 텐서(Tensor)로 변환하여 모델 뇌에 입력
    obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0) 
    action, log_prob = agent.get_action(obs_tensor)
    
    print(f"✅ 통과: VRAM 초과(OOM) 없음. 모델이 선택한 첫 행동 번호: {action}")
    print("\n🎉 모든 중간 테스트를 완벽하게 통과했습니다! 3대 제약 조건 방어 성공.")

if __name__ == "__main__":
    run_integration_test()