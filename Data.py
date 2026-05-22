import os
import time
import ccxt
import pandas as pd

# ---------------------------------------------------------
# 1. 바이낸스 CSV -> Parquet 변환 함수 (기존 코드 유지)
# ---------------------------------------------------------
def convert_to_parquet_and_delete(csv_file_path):
    if not os.path.exists(csv_file_path):
        print(f"오류: {csv_file_path} 파일이 폴더에 없습니다. 이름을 확인해 주세요.")
        return
        
    print(f"\n[1단계] {csv_file_path} 데이터를 읽는 중입니다...")
    df = pd.read_csv(csv_file_path)

    parquet_file_path = csv_file_path.replace('.csv', '.parquet')
    df.to_parquet(parquet_file_path, engine='pyarrow')

    os.remove(csv_file_path)
    print(f"-> 변환 완료: {parquet_file_path} 생성 및 원본 CSV 삭제됨.")

# ---------------------------------------------------------
# 2. [완전 교체] 비트겟 1분봉 무손실 수집 (네트워크 지연 방어)
# ---------------------------------------------------------
def fetch_bitget_1m_data(exchange, symbol='BTC/USDT:USDT', days_to_fetch=30):
    print(f"\n[2단계] 과거 {days_to_fetch}일치 1분봉 무손실 수집 시작")
    print("-> 로컬 네트워크 지연 및 거래소 Rate Limit 방어 로직 가동 중...")
    
    now = exchange.milliseconds()
    since = now - (days_to_fetch * 24 * 60 * 60 * 1000)
    all_data = []
    
    while since < now:
        try:
            ohlcv = exchange.fetch_ohlcv(symbol, '1m', since=since, limit=1000)
            if not ohlcv:
                break
            
            all_data.extend(ohlcv)
            since = ohlcv[-1][0] + 60000 
            time.sleep(0.1) 
            
        except ccxt.NetworkError as e:
            print(f"[통신 지연 감지] 5초 대기 후 재시도... ({e})")
            time.sleep(5)
        except ccxt.RateLimitExceeded:
            print("[Rate Limit 도달] 10초 대기 후 재시도...")
            time.sleep(10)
            
    df = pd.DataFrame(all_data, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    
    # [중요] 중복 데이터 제거 로직 적용 위치
    df.drop_duplicates(subset=['timestamp'], keep='last', inplace=True)
    
    df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
    
    print(f"-> 수집 완료: 총 {len(df)}개의 1분봉 캔들 확보")
    return df

# ---------------------------------------------------------
# 3. [신규 추가] 세력 지표(Whale Flow) 정밀 병합
# ---------------------------------------------------------
def merge_whale_flow(df_bitget, whale_parquet_path):
    print("\n[3단계] 비트겟 1분봉 + 바이낸스 세력 지표(Whale Flow) 정밀 병합")
    
    if not os.path.exists(whale_parquet_path):
        print(f"[경고] {whale_parquet_path} 파일이 없습니다. 세력 지표 없이 진행합니다.")
        return df_bitget
        
    df_whale = pd.read_parquet(whale_parquet_path)
    df_merged = pd.merge(df_bitget, df_whale, on='timestamp', how='left')
    df_merged.fillna(0, inplace=True) 
    
    print("-> 세력 지표 병합 완료! 모델 인지 데이터셋 구축 성공")
    return df_merged

# ---------------------------------------------------------
# 4. [수정 완료] 동적 리스크 관리 로직 (Test-Drive 지원)
# ---------------------------------------------------------
def calculate_position_size(capital_usd, p_entry, p_stop, is_test_mode=True):
    print("\n[4단계] 동적 리스크 관리 로직 가동 (Test-Drive 지원)")
    fee_rate = 0.0012 
    
    if capital_usd < 350:
        risk_rate = 0.15
        print(f"-> 소액 자본({capital_usd:.2f} USD): 최대 리스크 15% 적용")
    else:
        risk_rate = 0.03
        print(f"-> 정상 자본({capital_usd:.2f} USD): 최대 리스크 3% 적용")

    r_max = capital_usd * risk_rate
    denominator = abs(p_entry - p_stop) + (fee_rate * (p_entry + p_stop))
    q = r_max / denominator
    min_qty = 0.001
    
    if q < min_qty:
        if is_test_mode and capital_usd < 350:
            print(f"[경고] 산출 수량({q:.5f} BTC) 최소 단위 미만. 강제 {min_qty} BTC 진입")
            return min_qty
        else:
            print(f"[기각] 산출 수량({q:.5f} BTC) 최소 단위 미만. 거래 취소.")
            return 0.0

    print(f"-> 최종 진입 수량(Q) 승인: {q:.4f} BTC")
    return round(q, 4)