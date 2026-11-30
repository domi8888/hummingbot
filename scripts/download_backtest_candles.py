"""
Download Binance Vision daily futures klines for offline backtests.

Example:
    cd /Users/zhungxd/Documents/project/humming/hummingbot
    /Users/zhungxd/miniforge3/envs/hummingbot/bin/python scripts/download_backtest_candles.py \
      --symbol BTCUSDC --interval 1m --days 60 \
      --out-dir /Users/zhungxd/Documents/project/humming/backtests/data/BTC-USDC/1m
"""
import argparse
import io
import json
import urllib.error
import urllib.request
import zipfile
from datetime import date, timedelta
from pathlib import Path

BASE_URL = "https://data.binance.vision/data/futures/um/daily/klines"


def fetch_day(symbol: str, interval: str, day: date):
    name = f"{symbol}-{interval}-{day.isoformat()}"
    url = f"{BASE_URL}/{symbol}/{interval}/{name}.zip"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            payload = response.read()
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None, name
        raise
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        csv_name = archive.namelist()[0]
        return archive.read(csv_name), name


def main(symbol: str, interval: str, days: int, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    downloaded = []
    cursor = date.today() - timedelta(days=1)
    attempts = 0

    while len(downloaded) < days and attempts < days * 3:
        attempts += 1
        day = cursor - timedelta(days=attempts - 1)
        csv_path = out_dir / f"{symbol}-{interval}-{day.isoformat()}.csv"
        if csv_path.exists() and csv_path.stat().st_size > 0:
            print(f"skip {day} (exists)")
            downloaded.append(csv_path)
            continue
        try:
            content, name = fetch_day(symbol, interval, day)
        except Exception as exc:
            print(f"error {day}: {exc}")
            continue
        if content is None:
            print(f"skip {day} (not published)")
            continue
        csv_path.write_bytes(content)
        print(f"ok   {day} -> {csv_path.name} ({len(content) / 1024:.0f} KB)")
        downloaded.append(csv_path)

    downloaded.sort()
    if not downloaded:
        raise SystemExit("No candles downloaded.")

    combined = out_dir / f"{symbol}-{interval}-combined.csv"
    with combined.open("wb") as out:
        for index, path in enumerate(downloaded):
            with path.open("rb") as source:
                lines = source.readlines()
            if index == 0:
                out.writelines(lines)
            else:
                out.writelines(lines[1:])

    dates = [p.stem.replace(f"{symbol}-{interval}-", "") for p in downloaded]
    manifest = {
        "symbol": symbol,
        "interval": interval,
        "requested_days": days,
        "downloaded_days": len(downloaded),
        "first_day": dates[0],
        "last_day": dates[-1],
        "combined_csv": combined.name,
        "files": [p.name for p in downloaded],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nDownloaded {len(downloaded)} daily files to {out_dir}")
    print(f"Combined: {combined}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download Binance Vision futures klines")
    parser.add_argument("--symbol", default="BTCUSDC")
    parser.add_argument("--interval", default="1m")
    parser.add_argument("--days", type=int, default=60)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    main(args.symbol, args.interval, args.days, args.out_dir)
