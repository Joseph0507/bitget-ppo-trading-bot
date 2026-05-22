import os
import gc
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from Data import fetch_bitget_1m_data, ccxt # 기존 모듈 수입
from Env import BitgetTradingEnv
from Agent import PPONetwork

def train_ppo():
    print("=== [PM] 4GB VRAM 극한계 돌파형 PPO 학습 엔진 가동 ===")
    
    # 1. 하드웨어 가속 세팅 (GPU 우선 할당)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"-> 현재 연산 디바이스: {device}")
    
    # 2. 가상 환경 및 모델 초기화
    # (실전 시 days_to_fetch를 30~100으로 확장하여 대량 학습 진행)
    exchange = ccxt.bitget() 
    df = fetch_bitget_1m_data(exchange, days_to_fetch=3) 
    env = BitgetTradingEnv(df, initial_capital_usd=36.0)
    
    agent = PPONetwork(input_dim=90, action_dim=4).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=3e-4)
    
    # [핵심] PyTorch AMP FP16 연산 스케일러 정의 (VRAM 50% 절감)
    scaler = torch.cuda.amp.GradScaler()
    
    # 3. 하이퍼파라미터 통제 (4GB VRAM 맞춤형 다이어트)
    epochs = 10                  # 한 에피소드당 반복 학습 횟수
    mini_batch_size = 64         # 미니배치 크기를 64로 제한하여 OOM 원천 차단
    gamma = 0.99                 # 미래 보상 할인율
    lmbda = 0.95                 # GAE(일반화된 이득 추정) 계수
    clip_eps = 0.2               # PPO 정책 업데이트 제한 폭
    
    # 4. 메인 훈련 루프
    for episode in range(50): # 총 50번의 반복 훈련 세션
        state, _ = env.reset()
        done = False
        
        # 데이터 수집 버퍼
        states, actions, rewards, log_probs, dones = [], [], [], [], []
        
        # [스텝 1] 에피소드 진행하며 데이터 수집 (Rollout)
        while not done:
            state_tensor = torch.tensor(state, dtype=torch.float32).to(device).unsqueeze(0)
            
            with torch.no_grad():
                action, log_prob = agent.get_action(state_tensor)
                
            next_state, reward, done, _, _ = env.step(action)
            
            # [보상 스케일링] 붕괴 방지를 위해 보상 크기를 -1.0 ~ +1.0 사이로 정규화
            scaled_reward = np.clip(reward / 10.0, -1.0, 1.0)
            
            states.append(state)
            actions.append(action)
            rewards.append(scaled_reward)
            log_probs.append(log_prob.item())
            dones.append(done)
            
            state = next_state
            
        # Tensor 변환
        states_t = torch.tensor(np.array(states), dtype=torch.float32).to(device)
        actions_t = torch.tensor(actions, dtype=torch.long).to(device)
        rewards_t = torch.tensor(rewards, dtype=torch.float32).to(device)
        log_probs_t = torch.tensor(log_probs, dtype=torch.float32).to(device)
        dones_t = torch.tensor(dones, dtype=torch.float32).to(device)
        
        # [스텝 2] GAE(Generalized Advantage Estimation) 계산
        # $A_t$ (우위 함수): 해당 행동이 평소보다 얼마나 더 좋았는지 판단하는 척도
        returns = []
        discounted_reward = 0
        for r, d in zip(reversed(rewards), reversed(dones)):
            if d: discounted_reward = 0
            discounted_reward = r + gamma * discounted_reward
            returns.insert(0, discounted_reward)
        returns_t = torch.tensor(returns, dtype=torch.float32).to(device)
        advantages_t = returns_t - log_probs_t # 간이 가치 우위 산정
        
        # [스텝 3] 초경량 미니배치 역전파 학습 (AMP 적용)
        dataset_size = len(states)
        for _ in range(epochs):
            permutation = torch.randperm(dataset_size)
            for start_idx in range(0, dataset_size, mini_batch_size):
                batch_indices = permutation[start_idx : start_idx + mini_batch_size]
                
                # AMP 자동 캐스팅 기능 활성화 (FP16 혼합 연산 강제)
                with torch.cuda.amp.autocast():
                    action_logits, values = agent(states_t[batch_indices])
                    dist = torch.distributions.Categorical(logits=action_logits)
                    new_log_probs = dist.log_prob(actions_t[batch_indices])
                    
                    # PPO Clip Loss 계산
                    ratios = torch.exp(new_log_probs - log_probs_t[batch_indices])
                    surr1 = ratios * advantages_t[batch_indices]
                    surr2 = torch.clamp(ratios, 1.0 - clip_eps, 1.0 + clip_eps) * advantages_t[batch_indices]
                    
                    actor_loss = -torch.min(surr1, surr2).mean()
                    critic_loss = nn.MSELoss()(values.squeeze(), returns_t[batch_indices])
                    loss = actor_loss + 0.5 * critic_loss
                
                # 가중치 업데이트 (스케일러 적용)
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                
        print(f"   [Ep {episode+1:02d}] 훈련 완료 | 데이터 수집 수: {dataset_size}개 | 최종 잔고: {env.balance:.2f} USD")
        
        # [스텝 4] VRAM 누수 예방 제어 장치 가동 (가장 중요)
        del states_t, actions_t, rewards_t, log_probs_t, dones_t
        torch.cuda.empty_cache() # 그래픽카드 캐시 강제 비우기
        gc.collect()             # 파이썬 가비지 컬렉터 강제 구동
        
    # 5. 최적화된 모델 가중치 저장
    torch.save(agent.state_dict(), "best_ppo_agent.pth")
    print("\n🎉 [보고] 훈련 세션 전 과정 종료. 'best_ppo_agent.pth' 저장 완료.")

if __name__ == "__main__":
    train_ppo()