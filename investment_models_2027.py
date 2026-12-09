#!/usr/bin/env python3
"""Five evidence-driven equity models for a 16-stock 2027 watchlist.

Inputs (CSV files in --data):
  prices.csv: date,ticker,adj_close
  analyst.csv: date,ticker,target,eps_fwd[,analyst]  (dated consensus snapshots)
  fundamentals.csv: date,ticker,forward_pe,fcf_yield,net_debt_ebitda,dilution_yoy

Prices must be adjusted for splits/dividends. No fabricated observations or
probabilities. Fundamental fields are decimal fractions where appropriate:
fcf_yield=.05 means 5%, dilution_yoy=.03 means 3%.

Outputs in --out: historical.csv, revisions.csv, fundamentals.csv,
monte_carlo.csv, backtest_predictions.csv, backtest_summary.csv,
Missing source data produce empty/NaN outputs, never guesses.

Install: pip install numpy pandas
Run: python investment_models_2027.py --data ./data --out ./results
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

TICKERS = ['MU','SNDK','NVDA','AVGO','AMD','MRVL','AMAT','LRCX','SNPS','ANET','DELL','ORCL','CRWV','NBIS','VRT','GEV']
SEED = 2027


def load_csv(path, required):
    if not path.exists():
        print(f'NOT PROVIDED: {path}; dependent outputs will be unavailable')
        return pd.DataFrame(columns=required)
    df = pd.read_csv(path)
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f'{path}: missing columns {sorted(missing)}')
    df['date'] = pd.to_datetime(df['date'], errors='raise')
    df = df[df['ticker'].isin(TICKERS)].copy()
    if df.duplicated(['date','ticker']).any():
        raise ValueError(f'{path}: duplicate ticker/date. Aggregate to one dated consensus snapshot first.')
    for col in required:
        if col not in ('date','ticker'):
            df[col] = pd.to_numeric(df[col], errors='coerce')
    return df.sort_values(['ticker','date']).reset_index(drop=True)


def monthly_prices(prices):
    if prices.empty: return pd.DataFrame()
    if (prices['adj_close'] <= 0).any(): raise ValueError('Adjusted prices must be positive')
    return (prices.assign(month=prices['date'].dt.to_period('M'))
            .sort_values('date').groupby(['ticker','month'],as_index=False).tail(1)
            [['ticker','date','adj_close']].sort_values(['ticker','date']).reset_index(drop=True))


def historical(prices):
    mp = monthly_prices(prices)
    rows=[]
    for t in TICKERS:
        p = mp.loc[mp.ticker==t, 'adj_close'].to_numpy(dtype=float) if not mp.empty else np.array([])
        r = p[1:]/p[:-1]-1 if len(p)>1 else np.array([])
        if len(r)<12:
            rows.append(dict(ticker=t,months=len(r),vol_ann=np.nan,return_ann=np.nan,
                             max_drawdown=np.nan,p05_month=np.nan,p50_month=np.nan,p95_month=np.nan))
            continue
        dd=p/np.maximum.accumulate(p)-1
        rows.append(dict(ticker=t,months=len(r),vol_ann=np.std(r,ddof=1)*np.sqrt(12),
                         return_ann=(p[-1]/p[0])**(12/len(r))-1,
                         max_drawdown=dd.min(),p05_month=np.quantile(r,.05),
                         p50_month=np.median(r),p95_month=np.quantile(r,.95)))
    return pd.DataFrame(rows)


def revisions(analyst, asof):
    rows=[]
    for t in TICKERS:
        x=analyst[(analyst.ticker==t)&(analyst.date<=asof)].sort_values('date')
        current=x.iloc[-1] if len(x) else None
        result=dict(ticker=t,asof=asof.date(),target=np.nan,eps_fwd=np.nan,
                    target_rev_30d=np.nan,target_rev_90d=np.nan,
                    eps_rev_30d=np.nan,eps_rev_90d=np.nan,latest_date=None)
        if current is not None:
            result.update(target=current.target,eps_fwd=current.eps_fwd,latest_date=current.date.date())
            for days in (30,90):
                old=x[x.date<=asof-pd.Timedelta(days=days)]
                if len(old):
                    prev=old.iloc[-1]
                    for key,col in [('target','target'),('eps','eps_fwd')]:
                        a=current[col]; b=prev[col]
                        if pd.notna(a) and pd.notna(b) and b>0:
                            result[f'{key}_rev_{days}d']=a/b-1
        rows.append(result)
    return pd.DataFrame(rows)


def fundamental_snapshot(fundamentals, asof):
    rows=[]
    for t in TICKERS:
        x=fundamentals[(fundamentals.ticker==t)&(fundamentals.date<=asof)].sort_values('date')
        r=dict(ticker=t,latest_date=None,forward_pe=np.nan,fcf_yield=np.nan,
               net_debt_ebitda=np.nan,dilution_yoy=np.nan,valuation_score=np.nan)
        if len(x):
            q=x.iloc[-1]
            for k in ('forward_pe','fcf_yield','net_debt_ebitda','dilution_yoy'): r[k]=q[k]
            r['latest_date']=q.date.date()
            # Transparent heuristic, NOT an empirical probability or a buy rating.
            # Positive P/E required; missing inputs never silently become neutral.
            vals=[r[k] for k in ('forward_pe','fcf_yield','net_debt_ebitda','dilution_yoy')]
            if all(pd.notna(v) for v in vals) and r['forward_pe']>0:
                pe,fcf,debt,dil=vals
                r['valuation_score']=float(np.clip(50 + 15*np.tanh((25-pe)/20)
                    + 15*np.tanh(fcf/.05) - 10*np.tanh(debt/3)
                    - 10*np.tanh(dil/.05),0,100))
        rows.append(r)
    return pd.DataFrame(rows)


def scenario_mc(prices, analyst, asof, paths=20000, months=12, seed=SEED):
    """Historical bootstrap with analyst-target drift as a tunable scenario.

    The target is NOT assumed to be true: drift_weight=0.25 means 25% of the
    log gap to consensus over 12 months; 75% of drift is historical mean.
    Reported probabilities are CONDITIONAL on this assumption.
    """
    mp=monthly_prices(prices)
    rev=revisions(analyst,asof).set_index('ticker')
    rng=np.random.default_rng(seed)
    out=[]
    for t in TICKERS:
        x=mp[(mp.ticker==t)&(mp.date<=asof)].sort_values('date') if not mp.empty else pd.DataFrame()
        p=x.adj_close.to_numpy(dtype=float) if len(x) else np.array([])
        if len(p)<25:
            out.append(dict(ticker=t,history_months=max(len(p)-1,0),status='insufficient_history'))
            continue
        lr=np.diff(np.log(p))
        target=rev.loc[t,'target']
        gap=np.log(target/p[-1])/12 if pd.notna(target) and target>0 else 0.0
        drift_weight=.25 if pd.notna(target) and target>0 else 0.0
        shifted=lr-lr.mean()+((1-drift_weight)*lr.mean()+drift_weight*gap)
        draws=rng.choice(shifted,size=(paths,months),replace=True)
        end=p[-1]*np.exp(draws.sum(axis=1))
        ret=end/p[-1]-1
        out.append(dict(ticker=t,history_months=len(lr),status='conditional_model',
                        spot=p[-1],target=target,drift_weight=drift_weight,
                        bear_p10=float(np.quantile(end,.1)),base_p50=float(np.median(end)),
                        bull_p90=float(np.quantile(end,.9)),expected_return=float(ret.mean()),
                        prob_positive=float((ret>0).mean()),prob_loss_30=float((ret<=-.3).mean()),
                        prob_2x=float((ret>=1).mean()),prob_3x=float((ret>=2).mean()),
                        prob_reach_target=float((end>=target).mean()) if pd.notna(target) else np.nan,
                        expected_shortfall_5=float(ret[ret<=np.quantile(ret,.05)].mean())))
    return pd.DataFrame(out)


def backtest(prices, analyst, fundamentals, start='2022-01-31', horizon=3):
    """Quarterly point-in-time walk-forward cross-sectional ranking.

    Revisions and fundamentals are joined using last record available AS OF
    each decision date. No full-sample normalization or future leakage.
    Only complete observations are scored; unavailable stocks are excluded.
    Performance is a descriptive signal test, not a trading P&L (no costs).
    """
    mp=monthly_prices(prices)
    if mp.empty: return pd.DataFrame(),pd.DataFrame()
    wide=mp.pivot(index='date',columns='ticker',values='adj_close').sort_index()
    dates=wide.index[wide.index>=pd.Timestamp(start)][::horizon]
    records=[]
    for d in dates:
        idx=wide.index.get_loc(d)
        if idx+horizon>=len(wide): continue
        past=wide.loc[:d]
        if len(past)<13: continue
        r=revisions(analyst,d).set_index('ticker')
        f=fundamental_snapshot(fundamentals,d).set_index('ticker')
        for t in TICKERS:
            if t not in wide or pd.isna(wide.at[d,t]) or pd.isna(wide.iloc[idx+horizon][t]): continue
            hist=past[t].dropna()
            if len(hist)<13 or hist.index[-1]!=d: continue
            momentum=hist.iloc[-1]/hist.iloc[-7]-1 if len(hist)>=7 else np.nan
            rev=r.at[t,'target_rev_90d']; val=f.at[t,'valuation_score']
            if any(pd.isna(z) for z in (momentum,rev,val)): continue
            forward=wide.iloc[idx+horizon][t]/wide.at[d,t]-1
            records.append(dict(date=d,ticker=t,momentum_6m=momentum,
                                target_revision_90d=rev,valuation_score=val,
                                forward_return=forward))
    df=pd.DataFrame(records)
    if df.empty:return df,pd.DataFrame()
    # Rank cross-sectionally only using information available on that date.
    for col in ('momentum_6m','target_revision_90d','valuation_score'):
        df[col+'_rank']=df.groupby('date')[col].rank(pct=True)
    df['score']=df[[c+'_rank' for c in ('momentum_6m','target_revision_90d','valuation_score')]].mean(axis=1)
    df['rank']=df.groupby('date')['score'].rank(ascending=False,method='first')
    # Require at least 5 names per rebalance to interpret top-quintile tests.
    eligible=df.groupby('date').filter(lambda x:len(x)>=5).copy()
    if eligible.empty:return df,pd.DataFrame()
    eligible['top']=eligible.groupby('date')['score'].transform(lambda x:x>=x.quantile(.8))
    periods=eligible.groupby('date').apply(lambda x:pd.Series({
        'top_return':x.loc[x.top,'forward_return'].mean(),
        'universe_return':x.forward_return.mean(), 'n':len(x)}),include_groups=False)
    periods['excess']=periods.top_return-periods.universe_return
    summary=pd.DataFrame([dict(periods=len(periods),mean_excess=periods.excess.mean(),
        hit_rate=(periods.excess>0).mean(),mean_top_return=periods.top_return.mean(),
        mean_universe_return=periods.universe_return.mean(),
        note='Overlapping periods avoided; excludes trading costs and delisted names.')])
    return df,summary


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data',type=Path,default=Path('data'))
    ap.add_argument('--out',type=Path,default=Path('results'))
    ap.add_argument('--asof',default='2026-12-08')
    ap.add_argument('--paths',type=int,default=20000)
    args=ap.parse_args()
    if args.paths<1000 or args.paths>1000000: ap.error('--paths must be 1000..1000000')
    asof=pd.Timestamp(args.asof)
    p=load_csv(args.data/'prices.csv',['date','ticker','adj_close'])
    a=load_csv(args.data/'analyst.csv',['date','ticker','target','eps_fwd'])
    f=load_csv(args.data/'fundamentals.csv',['date','ticker','forward_pe','fcf_yield','net_debt_ebitda','dilution_yoy'])
    for name,df in [('prices',p),('analyst',a),('fundamentals',f)]:
        if not df.empty:
            # Strictly remove observations after as-of from live estimation.
            print(f'{name}: {len(df)} rows loaded; historical backtest uses point-in-time records')
    args.out.mkdir(parents=True,exist_ok=True)
    outputs={'historical':historical(p[p.date<=asof]),
             'revisions':revisions(a,asof),
             'fundamentals':fundamental_snapshot(f,asof),
             'monte_carlo':scenario_mc(p[p.date<=asof],a,asof,args.paths)}
    pred,summary=backtest(p[p.date<=asof],a[a.date<=asof],f[f.date<=asof])
    outputs['backtest_predictions']=pred
    outputs['backtest_summary']=summary
    for name,df in outputs.items():
        df.to_csv(args.out/(name+'.csv'),index=False)
        print(f'{name}: {len(df)} rows')
    print('Done. Empty outputs indicate missing data, not zero returns.')

if __name__=='__main__': main()
