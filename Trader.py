import asyncio
import websockets
import json
import torch
import numpy as np
import pandas as pd
import ccxt.async_support as ccxt
import os
from dotenv import load_dotenv
from Agent import PPONetwork
from Data import calculate_position_size

class BitgetLiveTrader:
    def __init__(self):
        print("=== [PM] 5주 차 실전 비동기 웹소켓 매매 엔진 가동 ===")
        load_dotenv()
        
        # 1. 4GB VRAM 최적화 AI 뇌 로드
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.agent = PPONetwork(input_dim=90, action_dim=4).to(self.device)
        self.agent.load_state_dict(torch.load("best_ppo_agent.pth", map_location=self.device))
        self.agent.eval() # 학습 모드 종료, 추론(Inference) 모드 강제
        print("✅ [완료] PPO AI 뇌 이식 성공 (best_ppo_agent.pth)")

        self.exchange = ccxt.bitget({'enableRateLimit': True})
        
        # 2. 하이브리드 데이터 버퍼 및 모의 투자(Paper Trading) 지갑
        self.df_buffer = pd.DataFrame()
        self.is_running = True
        
        # 모의 투자용 가상 지갑 (초기 자본 36달러)
        self.balance = 36.0 
        self.position = 0
        self.entry_price = 0.0
        self.qty = 0.0

    async def fetch_initial_history(self):
        """[콜드 스타트 해결] 과거 3일 치 데이터를 분할(Pagination)하여 안전하게 로드"""
        print("[시스템] 1시간 추세선(50h SMA) 계산을 위한 초기 과거 데이터 로드 중 (분할 요청)...")
        
        all_ohlcv = []
        # 3일 전(약 4320분) 시간 계산
        since = self.exchange.milliseconds() - (3 * 24 * 60 * 60 * 1000)
        
        # 1000개씩 분할해서 총 4000개 이상 긁어오기 (비트겟 API 1000개 제한 돌파)
        while len(all_ohlcv) < 4000:
            ohlcv = await self.exchange.fetch_ohlcv('BTC/USDT:USDT', '1m', since, limit=1000)
            if not ohlcv:
                break
            all_ohlcv.extend(ohlcv)
            # 마지막으로 가져온 캔들의 다음 분(minute)부터 다시 검색
            since = ohlcv[-1][0] + 60000 
            await asyncio.sleep(0.1) # 거래소 요청 제한(Rate Limit) 방어
            
        df = pd.DataFrame(all_ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        
        # 중복 캔들 제거 및 시간순 정렬 (데이터 무결성 확보)
        df.drop_duplicates(subset=['timestamp'], inplace=True)
        df.sort_values('timestamp', inplace=True)
        
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df.set_index('timestamp', inplace=True)
        self.df_buffer = df
        
        print(f"✅ [완료] 초기 과거 데이터 {len(self.df_buffer)}개 캔들 확보 완료")

    async def stream_websocket_data(self):
        """[눈] 비트겟 V2 도쿄 서버와 0.01초 단위 실시간 데이터 수신"""
        url = "wss://ws.bitget.com/v2/ws/public"
        subscribe_msg = {"op": "subscribe", "args": [{"instType": "USDT-FUTURES", "channel": "candle1m", "instId": "BTCUSDT"}]}
        
        async with websockets.connect(url, ping_interval=20, ping_timeout=20) as ws:
            await ws.send(json.dumps(subscribe_msg))
            print("✅ [완료] 웹소켓 V2 스트림 연결. 실시간 데이터 수신 시작...\n")
            
            while self.is_running:
                try:
                    response = await ws.recv()
                    data = json.loads(response)
                    
                    if 'data' in data and len(data['data']) > 0:
                        c = data['data'][0]
                        ts = pd.to_datetime(int(c[0]), unit='ms')
                        
                        # 버퍼의 마지막 행 업데이트 또는 새로운 1분봉 추가
                        self.df_buffer.loc[ts, ['open', 'high', 'low', 'close', 'volume']] = [
                            float(c[1]), float(c[2]), float(c[3]), float(c[4]), float(c[5])
                        ]
                        
                        # 메모리 절약을 위해 버퍼 크기를 4000개로 유지 (4GB VRAM 방어)
                        if len(self.df_buffer) > 4000:
                            self.df_buffer = self.df_buffer.iloc[1:]
                except Exception as e:
                    await asyncio.sleep(1)

    def _get_current_state(self):
        """[데이터 압축] 실시간 버퍼를 90차원 1D 벡터(FP16)로 변환"""
        if len(self.df_buffer) < 3000: return None
        
        df = self.df_buffer.copy()
        features = pd.DataFrame(index=df.index)
        
        features['close_pct'] = df['close'].pct_change() * 100
        features['volume_log'] = np.log1p(df['volume'])
        
        # RSI 14
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / (loss + 1e-9)
        rsi = 100 - (100 / (1 + rs))
        features['RSI'] = rsi
        
        # 3중 생존 필터 (1시간 추세, 극단적 RSI, 거래량 폭발)
        sma_50h = df['close'].rolling(window=3000).mean()
        vol_sma_10 = df['volume'].rolling(window=10).mean().shift(1)
        volume_surge = df['volume'] > (vol_sma_10 * 2.0)
        
        features['Long_Valid'] = ((df['close'] > sma_50h) & (rsi < 20) & volume_surge).astype(float)
        features['Short_Valid'] = ((df['close'] < sma_50h) & (rsi > 80) & volume_surge).astype(float)
        
        current_price = df['close'].iloc[-1]
        entry_ratio = (current_price / self.entry_price - 1) if self.entry_price > 0 else 0.0
        pnl_ratio = (self.balance / 36.0) - 1
        
        features['My_Position'] = self.position
        features['My_Entry_Ratio'] = entry_ratio
        features['My_Capital_Ratio'] = self.balance / 36.0
        features['My_PnL_Ratio'] = pnl_ratio
        
        features.replace([np.inf, -np.inf], 0, inplace=True)
        features.fillna(0, inplace=True)
        
        # 최근 10스텝 추출 (9지표 x 10스텝 = 90차원)
        recent_10 = features.iloc[-10:].values.astype(np.float16).flatten()
        return recent_10, current_price, features['Long_Valid'].iloc[-1], features['Short_Valid'].iloc[-1]

    async def ai_inference_loop(self):
        """[뇌] 실시간 AI 판단 및 모의 투자 로직 가동"""
        while self.is_running:
            await asyncio.sleep(1.0) # 1초마다 차트 감시 (과부하 방지)
            
            state_data = self._get_current_state()
            if state_data is None: continue
            
            obs, current_price, long_valid, short_valid = state_data
            
            # --- 익절/손절 실시간 감시 (손익비 1:2 강제) ---
            if self.position != 0:
                pnl_percent = (current_price - self.entry_price) / self.entry_price
                if self.position == -1: pnl_percent = -pnl_percent
                
                if pnl_percent <= -0.015 or pnl_percent >= 0.030:
                    pnl_usd = (self.entry_price * self.qty) * pnl_percent
                    self.balance += pnl_usd - (current_price * self.qty * 0.0012)
                    print(f"\n[청산] 목표가/손절가 도달! 손익: {pnl_usd:.2f} USD | 잔고: {self.balance:.2f} USD")
                    self.position, self.entry_price, self.qty = 0, 0.0, 0.0
                    continue

            # --- AI 뇌 가동 (추론) ---
            obs_tensor = torch.tensor(obs, dtype=torch.float32).to(self.device).unsqueeze(0)
            with torch.no_grad(): # 역전파 차단 (VRAM 극도 절약)
                action_logits, _ = self.agent(obs_tensor)
                action = torch.argmax(action_logits).item() # 가장 확률이 높은 행동 선택
            
            print(f"\r[실시간 감시] 현재가: {current_price:.2f} | 잔고: {self.balance:.2f} USD | 포지션: {self.position} | AI Action: {action}", end="")

            # --- 진입 로직 (게이트키퍼 연동) ---
            if action == 1 and self.position == 0 and long_valid == 1.0:
                print(f"\n🎯 [AI 포착] 롱(매수) 타점 확인! 현재가: {current_price}")
                q = calculate_position_size(self.balance, current_price, current_price * 0.985, is_test_mode=True)
                if q > 0:
                    self.position, self.entry_price, self.qty = 1, current_price, q
                    self.balance -= (current_price * q * 0.0012)
                    
            elif action == 2 and self.position == 0 and short_valid == 1.0:
                print(f"\n🎯 [AI 포착] 숏(매도) 타점 확인! 현재가: {current_price}")
                q = calculate_position_size(self.balance, current_price, current_price * 1.015, is_test_mode=True)
                if q > 0:
                    self.position, self.entry_price, self.qty = -1, current_price, q
                    self.balance -= (current_price * q * 0.0012)

    async def run(self):
        await self.fetch_initial_history()
        task1 = asyncio.create_task(self.stream_websocket_data())
        task2 = asyncio.create_task(self.ai_inference_loop())
        await asyncio.gather(task1, task2)

if __name__ == "__main__":
    trader = BitgetLiveTrader()
    try:
        asyncio.run(trader.run())
    except KeyboardInterrupt:
        print("\n\n[PM] 시스템을 안전하게 종료합니다.")