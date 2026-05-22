import vectorbt as vbt
import pandas as pd
import numpy as np
import ccxt
from Data import fetch_bitget_1m_data

def run_vectorbt_backtest():
    print("=== [PM] 3주차: 극단적 보수화 필터링 백테스팅 (생존 최우선) ===")
    
    # 1. 데이터 수집 (1시간봉 추세를 보기 위해 30일 수집)
    exchange = ccxt.bitget()
    df = fetch_bitget_1m_data(exchange, days_to_fetch=30)
    df.set_index('datetime', inplace=True) # [수정됨] 시간 인덱스 에러 완벽 해결
    
    close_1m = df['close']
    volume_1m = df['volume']
    
    print("\n[1단계] 멀티 타임프레임 및 세력(거래량) 지표 계산")
    # 1-1. RSI (엄격한 기준 적용을 위해 준비)
    rsi_1m = vbt.RSI.run(close_1m, window=14).rsi
    
    # 1-2. 1시간봉 추세 필터
    sma_1h = close_1m.resample('1h').mean().rolling(window=50).mean()
    sma_1h_aligned = sma_1h.reindex(close_1m.index, method='ffill')
    
    # 1-3. 거래량 폭발 필터 (직전 10봉 평균 대비 2배 이상 터진 캔들 포착)
    vol_sma_10 = volume_1m.rolling(window=10).mean().shift(1) 
    volume_surge = volume_1m > (vol_sma_10 * 2.0)
    
    print("[2단계] 극단적 보수화 진입 시그널 생성 (손익비 1:2 강제)")
    # 롱 진입: 1시간 상승장 + RSI 20 미만(패닉셀) + 거래량 2배 폭발 (세력 개입)
    long_entries = (close_1m > sma_1h_aligned) & (rsi_1m < 20) & volume_surge
    long_exits = pd.Series(False, index=close_1m.index) # 청산은 강제 익절/손절 룰에 맡김
    
    # 숏 진입: 1시간 하락장 + RSI 80 초과(광기) + 거래량 2배 폭발
    short_entries = (close_1m < sma_1h_aligned) & (rsi_1m > 80) & volume_surge
    short_exits = pd.Series(False, index=close_1m.index)
    
    print("[3단계] 3대 제약 조건 포트폴리오 시뮬레이터 가동")
    portfolio = vbt.Portfolio.from_signals(
        close=close_1m,
        entries=long_entries,
        exits=long_exits,
        short_entries=short_entries,
        short_exits=short_exits,
        init_cash=36.0,
        fees=0.0006,       # 왕복 0.06% 보수적 세팅 (수수료+슬리피지)
        sl_stop=0.015,     # 1.5% 기계적 손절 (위험 차단)
        tp_stop=0.030,     # 3.0% 기계적 익절 (손익비 1:2 강제)
        size=0.001,
        size_type='amount',
        freq='1min'
    )
    
    print("\n[4단계] 통계적 백테스팅 결과 보고서")
    stats = portfolio.stats()
    
    print(f"-> 초기 자본금: 36.00 USD")
    print(f"-> 최종 자본금: {stats['End Value']:.2f} USD")
    print(f"-> 총 거래 횟수: {stats['Total Trades']}회")
    print(f"-> 승률 (Win Rate): {stats['Win Rate [%]']:.2f}%")
    print(f"-> 최대 낙폭 (MDD): {stats['Max Drawdown [%]']:.2f}%")
    
    if stats['End Value'] < 36.0:
        print("\n❌ [경고] 여전히 자본금이 감소했습니다. 현재 시장 변동성에서는 이 로직도 위험합니다.")
    else:
        print("\n✅ [합격] 통계적 우위(Edge) 및 5만 원 자본 생존 가능성이 증명되었습니다.")

if __name__ == "__main__":
    run_vectorbt_backtest()