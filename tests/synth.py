import numpy as np, pandas as pd
from agentweather import config as C
from agentweather.transform import RAW_COLS
def synth(days=60, seed=0):
    rng=np.random.default_rng(seed)
    ts=pd.date_range(end=pd.Timestamp.now(tz="UTC").floor("h"), periods=days*24, freq="h")
    h=np.arange(len(ts))
    hr=(ts.hour+5)%24
    temp=28+5*np.sin(2*np.pi*(hr-9)/24)+rng.normal(0,.8,len(ts))
    pm25=60+30*np.sin(2*np.pi*(hr-3)/24)+np.cumsum(rng.normal(0,2,len(ts)))*0.3+rng.normal(0,5,len(ts))
    df=pd.DataFrame({"city":"Karachi","ts":ts,"aqi_aqicn":np.nan,"aqi_owm":np.nan,"aqi":np.nan,
        "pm25":np.clip(pm25,3,300),"pm10":np.clip(pm25*1.8,5,500),"o3":1.,"no2":1.,"so2":1.,"co":1.,
        "temp_c":temp,"humidity":np.clip(70-(temp-28)*3+rng.normal(0,3,len(ts)),10,100),
        "pressure":1008+rng.normal(0,2,len(ts)),"wind_speed":np.clip(4+2*np.sin(2*np.pi*hr/24)+rng.normal(0,1,len(ts)),0,None),
        "wind_deg":(200+rng.normal(0,25,len(ts)))%360,"precip_mm":np.where(rng.random(len(ts))<.05,rng.exponential(2,len(ts)),0.),
        "clouds":rng.uniform(0,100,len(ts)),"uvi":np.clip(9*np.sin(np.pi*(ts.hour+5-6)/12),0,None)*(ts.hour+5>=6),
        "src_aqicn":0,"src_owm":1,"src_om":1})
    from agentweather.aqi import pm_to_aqi
    df["aqi_owm"]=[pm_to_aqi(a,b) for a,b in zip(df.pm25,df.pm10)]; df["aqi"]=df.aqi_owm
    df["ts_key"]=(df.ts.astype("int64")//10**9//3600).astype("int64")
    return df[RAW_COLS]
