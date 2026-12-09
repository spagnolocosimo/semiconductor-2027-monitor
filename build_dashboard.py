#!/usr/bin/env python3
"""Embed CSV model outputs into a self-contained, offline-readable dashboard."""
import argparse
import json
from datetime import datetime,timezone
from pathlib import Path
import pandas as pd
from investment_models_2027 import TICKERS
ROOT=Path(__file__).resolve().parent
FILES=['historical','revisions','fundamentals','monte_carlo','backtest_summary']

def build(results,output):
    payload={'tickers':TICKERS,'generated':datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}
    for name in FILES:
        path=results/(name+'.csv')
        if not path.exists() or path.stat().st_size==0:
            payload[name]=[]
            continue
        try:
            df=pd.read_csv(path)
            payload[name]=json.loads(df.to_json(orient='records',date_format='iso'))
        except pd.errors.EmptyDataError:
            payload[name]=[]
    template=(ROOT/'dashboard_template.html').read_text()
    serialized=json.dumps(payload,separators=(',',':')).replace('<','\\u003c')
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(template.replace('__DATA_JSON__',serialized),encoding='utf-8')
    print('Dashboard:',output)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,default=ROOT/'results');p.add_argument('--output',type=Path,default=ROOT/'dashboard.html');a=p.parse_args();build(a.results,a.output)
