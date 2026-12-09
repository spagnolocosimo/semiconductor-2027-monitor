#!/usr/bin/env python3
"""Fetch market prices, append dated research snapshots, and run five models.
Never backfills analyst or fundamental history from today's values.
"""
import argparse
import json
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path
import pandas as pd
from investment_models_2027 import TICKERS

ROOT=Path(__file__).resolve().parent


def append_snapshot(path, frame):
    path.parent.mkdir(parents=True,exist_ok=True)
    if frame.empty: return
    if path.exists():
        old=pd.read_csv(path)
        frame=pd.concat([old,frame],ignore_index=True)
    frame=frame.drop_duplicates(['date','ticker'],keep='last').sort_values(['ticker','date'])
    frame.to_csv(path,index=False)


def fetch(asof, start, data, offline=False):
    if offline:
        print('OFFLINE: using existing CSV inputs; no live-data claims')
        return
    try:
        import yfinance as yf
    except ImportError as e:
        raise RuntimeError('Install requirements.txt before live fetching') from e
    prices=[]; analysts=[]; funds=[]; errors=[]
    for ticker in TICKERS:
        try:
            obj=yf.Ticker(ticker)
            hist=obj.history(start=start.isoformat(),end=(asof+timedelta(days=1)).isoformat(),
                             auto_adjust=True,actions=False)
            if hist.empty: raise RuntimeError('empty price history')
            for dt,row in hist.iterrows():
                close=row.get('Close')
                if pd.notna(close) and float(close)>0:
                    prices.append(dict(date=dt.date().isoformat(),ticker=ticker,adj_close=float(close)))
            info=obj.info or {}
            # Quote snapshots, not dated historical research records. Never infer prior values.
            target=info.get('targetMeanPrice'); eps=info.get('forwardEps')
            if target is not None and eps is not None:
                analysts.append(dict(date=asof.isoformat(),ticker=ticker,target=target,eps_fwd=eps))
            cap=info.get('marketCap'); fcf=info.get('freeCashflow')
            debt=info.get('totalDebt'); cash=info.get('totalCash'); ebitda=info.get('ebitda')
            debt_multiple=((debt or 0)-(cash or 0))/ebitda if debt is not None and cash is not None and ebitda and ebitda>0 else None
            funds.append(dict(date=asof.isoformat(),ticker=ticker,forward_pe=info.get('forwardPE'),
                              fcf_yield=fcf/cap if fcf is not None and cap and cap>0 else None,
                              net_debt_ebitda=debt_multiple,dilution_yoy=None))
        except Exception as exc:
            errors.append({'ticker':ticker,'error':str(exc)[:300]})
            print(f'WARN {ticker}: {exc}',file=sys.stderr)
    if not prices: raise RuntimeError('No valid prices downloaded; refusing to report a successful refresh')
    append_snapshot(data/'prices.csv',pd.DataFrame(prices))
    append_snapshot(data/'analyst.csv',pd.DataFrame(analysts,columns=['date','ticker','target','eps_fwd']))
    append_snapshot(data/'fundamentals.csv',pd.DataFrame(funds,columns=['date','ticker','forward_pe','fcf_yield','net_debt_ebitda','dilution_yoy']))
    (data/'fetch_status.json').write_text(json.dumps({'asof':str(asof),'prices_tickers':len(set(p['ticker'] for p in prices)),
        'analyst_snapshots':len(analysts),'fundamental_snapshots':len(funds),
        'errors':errors,'source':'Yahoo Finance via yfinance; as-of ingestion date, not publication date',
        'warning':'Forward P/E and analyst consensus are unverified vendor snapshots; dilution missing.'},indent=2))
    print(f'Fetched prices for {len(set(p["ticker"] for p in prices))}/16 stocks')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,default=ROOT/'data')
    ap.add_argument('--out',type=Path,default=ROOT/'results')
    ap.add_argument('--asof',type=date.fromisoformat,default=date.today())
    ap.add_argument('--start',type=date.fromisoformat,default=date(2017,1,1))
    ap.add_argument('--offline',action='store_true',help='Run existing local data, without network access')
    ap.add_argument('--paths',type=int,default=20000)
    args=ap.parse_args()
    if args.start>args.asof: ap.error('--start must not be after --asof')
    if not args.offline and args.asof != date.today():
        ap.error('Live analyst snapshots must be stamped with today; use --offline for historical as-of runs')
    fetch(args.asof,args.start,args.data,args.offline)
    cmd=[sys.executable,str(ROOT/'investment_models_2027.py'),'--data',str(args.data),
         '--out',str(args.out),'--asof',args.asof.isoformat(),'--paths',str(args.paths)]
    subprocess.run(cmd,check=True)
    from build_dashboard import build
    build(args.out,ROOT/'dashboard.html')
    # Completeness: no fabricated score when data is missing.
    status=pd.read_csv(args.out/'monte_carlo.csv')
    good=(status['status']=='conditional_model').sum()
    print(f'Completed pipeline: {good}/16 Monte Carlo estimates available')
    if good==0: print('WARNING: no Monte Carlo estimates. Check history and source coverage.')

if __name__=='__main__': main()
