import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

class PPONetwork(nn.Module):
    def __init__(self, input_dim=150, action_dim=4):
        super(PPONetwork, self).__init__()
        print("[Agent] 4GB VRAM 맞춤형 초경량 Actor-Critic 신경망 초기화 (입력 150차원)")
        
        # 1. 공통 특징 추출기 (Shared Feature Extractor)
        # 상태(150차원 1D 벡터)를 입력받아 핵심 패턴 128개로 압축 (메모리 최소화)
        self.shared = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU()
        )
        
        # 2. Actor (배우): "어떤 행동을 할까?" (확률 반환)
        self.actor = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim) # 4가지 행동(관망, 롱, 숏, 청산)에 대한 수치 출력
        )
        
        # 3. Critic (비평가): "지금 내 상태(포지션)가 얼마나 유리한가?" (가치 점수 반환)
        self.critic = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1) # 단일 가치(Value) 점수 출력
        )

    def forward(self, state):
        # 입력된 상태(state)에서 공통 패턴 추출
        features = self.shared(state)
        
        # 각 행동에 대한 선호도(logits)와 현재 상태의 가치(value) 계산
        action_logits = self.actor(features)
        value = self.critic(features)
        
        return action_logits, value

    def get_action(self, state):
        # [행동 선택 로직] 추론 시 행동 확률 분포 생성 및 샘플링
        action_logits, _ = self.forward(state)
        
        # Softmax로 수치를 0~1 사이의 확률로 변환
        action_probs = F.softmax(action_logits, dim=-1)
        
        # 분포에 따라 행동을 뽑음 (탐험적 선택)
        dist = Categorical(action_probs)
        action = dist.sample()
        
        # 선택된 행동과 그 행동을 할 확률의 로그값 반환 (학습 시 오차 계산용)
        return action.item(), dist.log_prob(action)