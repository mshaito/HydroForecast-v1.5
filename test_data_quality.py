import pandas as pd
import numpy as np
import pytest
from data_quality import monthly_quality, csv_monthly, contiguous_usable
from usgs_api import parse_daily


def test_leap_month_and_day_coverage():
    dates=pd.date_range("2020-01-01","2020-03-31")
    daily=pd.Series(5.,index=dates).drop(pd.Timestamp("2020-02-15"))
    daily.loc["2020-02-16"]=-1
    y,q=monthly_quality(daily,dates[0],dates[-1],.90,today="2021-01-01")
    assert q.loc["2020-02-01","expected_days"]==29
    assert q.loc["2020-02-01","valid_days"]==27
    assert q.loc["2020-02-01","missing_days"]==1
    assert q.loc["2020-02-01","invalid_days"]==1
    assert contiguous_usable(y).eq(5).all()
    y,q=monthly_quality(daily,dates[0],dates[-1],1,today="2021-01-01")
    with pytest.raises(ValueError,match="interior gap"):
        contiguous_usable(y)


def test_requested_boundaries_and_unfinished():
    dates=pd.date_range("2020-01-02","2020-04-15")
    y,q=monthly_quality(pd.Series(2.,index=dates),dates[0],dates[-1],today="2020-04-20")
    assert list(contiguous_usable(y).index)==list(pd.date_range("2020-02-01","2020-03-01",freq="MS"))
    assert q.status.iloc[0]=="Partial requested boundary"
    assert q.status.iloc[-1]=="Unfinished or future month"


def test_monthly_csv_and_duplicates():
    f=pd.DataFrame({"date":["2019-01-15","2019-03-01"],"observed":[1,5]})
    y,q=csv_monthly(f,"Monthly observations")
    assert q.status.iloc[1]=="Missing month"
    with pytest.raises(ValueError,match="interior gap"):
        contiguous_usable(y)
    with pytest.raises(ValueError,match="duplicate months"):
        csv_monthly(pd.concat([f,f]),"Monthly observations")


def test_sample():
    f=pd.read_csv("HydroForecast_sample_USGS_daily_2015_2024.csv")
    y,q=csv_monthly(f,"Daily observations")
    assert len(f)==3653 and len(contiguous_usable(y))==120
    assert q.coverage_pct.eq(100.).all()
    assert np.isclose(y.iloc[0],f.loc[f.date.str.startswith("2015-01"),"observed"].mean())


def test_series_selection_and_deduplication():
    def row(d,v,s,approval="Approved"):
        return {"properties":{"time":d,"value":v,"time_series_id":s,"unit_of_measure":"ft^3/s","approval_status":approval}}
    daily,meta=parse_daily([
        row("2020-01-01",100,"a","Provisional"),row("2020-01-01",5,"a"),
        row("2020-01-02",10,"a"),row("2020-01-03",20,"a"),row("2020-01-04",30,"b")])
    assert list(daily)==[5,10,20]
    assert meta["usgs_time_series_id"]=="a"
    assert meta["usgs_duplicate_records_removed"]==1
