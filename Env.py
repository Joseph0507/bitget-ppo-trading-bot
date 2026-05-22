import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
from Data import calculate_position_size

class BitgetTradingEnv(gym.Env):
    def __init__(self, df, initial_capital_usd=36.0):
        super(BitgetTradingEnv, self).__init__()
        print("[Env] 4GB VRAM 최적화 및 3중 생존 필터(Gatekeeper) 가동 중...")
        
        self.initial_capital = initial_capital_usd
        self.window_size = 10 
        self.num_features = 9 # 필터 상태값 2개 추가 (총 17개 지표)
        self.fee_rate = 0.0012
        
        self.raw_df = df.copy() 
        self.features_df = self._generate_mtf_features(df)
        
        # [핵심] VRAM 50% 절감을 위한 FP16 캐스팅 유지
        self.data = self.features_df.values.astype(np.float16) 
        
        self.action_space = spaces.Discrete(4) 
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, 
            shape=(self.window_size * self.num_features,), 
            dtype=np.float16
        )

    def _generate_mtf_features(self, df):
        features = pd.DataFrame(index=df.index)
        
        # 1. 기본 정규화 지표 (기존 유지)
        features['close_pct'] = df['close'].pct_change() * 100
        features['volume_log'] = np.log1p(df['volume'])
        
        # 2. RSI 계산
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / (loss + 1e-9)
        rsi = 100 - (100 / (1 + rs))
        features['RSI'] = rsi
        
        # 3. [신규 이식] 3중 생존 필터 계산 (Pandas 최적화 연산)
        # 50시간(3000분) SMA 추세선
        sma_50h = df['close'].rolling(window=3000).mean()
        # 직전 10분 평균 거래량 대비 2배 폭발 확인
        vol_sma_10 = df['volume'].rolling(window=10).mean().shift(1)
        volume_surge = df['volume'] > (vol_sma_10 * 2.0)
        
        # AI에게 현재 '진입 가능 상태'인지 알려주는 0 또는 1의 플래그(Flag)
        # (1시간 상승장 & RSI 20 미만 & 거래량 폭발)
        features['Long_Valid'] = ((df['close'] > sma_50h) & (rsi < 20) & volume_surge).astype(float)
        # (1시간 하락장 & RSI 80 초과 & 거래량 폭발)
        features['Short_Valid'] = ((df['close'] < sma_50h) & (rsi > 80) & volume_surge).astype(float)
        
        # 4. 내 포지션 상태
        features['My_Position'] = 0.0 
        features['My_Entry_Price_ratio'] = 0.0 
        features['My_Capital_Ratio'] = 1.0 
        features['My_Unrealized_PnL_ratio'] = 0.0
        
        features.replace([np.inf, -np.inf], 0, inplace=True)
        features.fillna(0, inplace=True)
        return features

    def reset(self, seed=None):
        super().reset(seed=seed)
        self.balance = self.initial_capital
        # 초기 스텝을 3000으로 밀어버림 (50시간 SMA 계산에 필요한 데이터 확보)
        self.current_step = max(self.window_size, 3000) 
        self.position = 0 
        self.entry_price = 0.0
        self.qty = 0.0
        return self._get_observation(), {}

    def _get_observation(self):
        obs = self.data[self.current_step - self.window_size : self.current_step].copy()
        current_price = self.raw_df['close'].iloc[self.current_step]
        entry_ratio = (current_price / self.entry_price - 1) if self.entry_price > 0 else 0.0
        pnl_ratio = (self.balance / self.initial_capital) - 1
        
        # 마지막 스텝에 내 계좌 상태 덮어쓰기
        obs[-1, -4:] = [self.position, entry_ratio, self.balance / self.initial_capital, pnl_ratio] 
        return obs.flatten()

    def step(self, action):
        current_price = self.raw_df['close'].iloc[self.current_step]
        long_valid = self.features_df['Long_Valid'].iloc[self.current_step] == 1.0
        short_valid = self.features_df['Short_Valid'].iloc[self.current_step] == 1.0
        
        reward = 0.0
        done = False

        # --- 진입 로직 (게이트키퍼 방어막 가동) ---
        if action == 1 and self.position == 0:  # 롱 진입 시도
            if not long_valid:
                reward = -1.0 # [통제] 허락되지 않은 자리에서 매매 시도 시 강력한 채찍질
            else:
                p_stop = current_price * 0.985 # 1.5% 손절
                q = calculate_position_size(self.balance, current_price, p_stop, is_test_mode=True)
                if q > 0:
                    self.position = 1
                    self.entry_price = current_price
                    self.qty = q
                    self.balance -= (current_price * q * self.fee_rate)
                    
        elif action == 2 and self.position == 0: # 숏 진입 시도
            if not short_valid:
                reward = -1.0 # [통제] 허락되지 않은 자리에서 매매 시도 시 강력한 채찍질
            else:
                p_stop = current_price * 1.015 # 1.5% 손절
                q = calculate_position_size(self.balance, current_price, p_stop, is_test_mode=True)
                if q > 0:
                    self.position = -1
                    self.entry_price = current_price
                    self.qty = q
                    self.balance -= (current_price * q * self.fee_rate)

        # --- 청산 로직 (손익비 1:2 강제) ---
        elif self.position != 0:
            pnl_percent = (current_price - self.entry_price) / self.entry_price
            if self.position == -1: pnl_percent = -pnl_percent
            
            # 기계적 손절(1.5%) 또는 목표가 익절(3.0%)에 도달했거나, AI가 자발적 청산(action==3)을 요구했을 때
            if pnl_percent <= -0.015 or pnl_percent >= 0.030 or action == 3:
                pnl_usd = (self.entry_price * self.qty) * pnl_percent
                self.balance += pnl_usd - (current_price * self.qty * self.fee_rate)
                reward = pnl_usd # 달러 수익을 그대로 보상으로 부여
                
                self.position = 0
                self.entry_price = 0.0
                self.qty = 0.0

        self.current_step += 1
        
        # 파산 조건
        if self.balance < 5.0:
            done = True
            reward = -10.0 
        elif self.current_step >= len(self.data) - 1:
            done = True

        return self._get_observation(), reward, done, False, {}