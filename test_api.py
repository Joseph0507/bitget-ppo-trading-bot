import os
import ccxt
from dotenv import load_dotenv

# 1. .env 파일 안에 있는 정보 불러오기
load_dotenv()

# 2. 비트겟 거래소 객체 생성
exchange = ccxt.bitget({
    'apiKey': os.getenv('BITGET_API_KEY'),
    'secret': os.getenv('BITGET_SECRET'),
    'password': os.getenv('BITGET_PASSPHRASE'), # 비트겟은 passphrase를 password란에 넣습니다.
    'enableRateLimit': True,
})

# 3. 연결 테스트 (선물 지갑 잔고 확인)
try:
    # type: 'swap'은 선물(Futures) 지갑을 의미합니다.
    balance = exchange.fetch_balance({'type': 'swap'})
    usdt_balance = balance['total'].get('USDT', 0)
    print("✅ 비트겟 API 연결 성공!")
    print(f"💰 현재 선물 지갑 잔고: {usdt_balance} USDT")
except Exception as e:
    print("❌ API 연결 실패. 아래 에러 메시지를 확인해주세요:")
    print(e)
    