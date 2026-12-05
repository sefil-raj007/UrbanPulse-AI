"""Reproducible synthetic public transport telemetry and urban analytics."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Illustrative coordinates near Mangaluru; these are not official bus routes.
ROUTES = {
    'R01': ('North corridor', [(12.872,74.842),(12.906,74.827),(12.944,74.806),(12.985,74.795)]),
    'R02': ('East corridor', [(12.872,74.842),(12.884,74.878),(12.895,74.915),(12.916,74.952)]),
    'R03': ('South corridor', [(12.872,74.842),(12.845,74.849),(12.817,74.864),(12.792,74.880)]),
    'R04': ('Central connector', [(12.845,74.849),(12.868,74.864),(12.890,74.875),(12.906,74.827)]),
}
FEATURES = ['hour','weekend','remaining_km','speed_kmh','traffic_index','occupancy_pct','rain']
DEMAND_FEATURES = ['hour','weekend','traffic_index','rain']


def distance(a, b):
    """Approximate local great-circle distance in kilometres."""
    a,b=np.radians(a),np.radians(b)
    d=b-a
    h=np.sin(d[0]/2)**2+np.cos(a[0])*np.cos(b[0])*np.sin(d[1]/2)**2
    return float(6371*2*np.arcsin(np.sqrt(np.clip(h,0,1))))


def route_position(points, progress):
    lengths=np.array([distance(a,b) for a,b in zip(points,points[1:])])
    total=lengths.sum(); travelled=np.clip(progress,0,1)*total
    idx=min(int(np.searchsorted(np.cumsum(lengths),travelled,side='right')),len(lengths)-1)
    before=lengths[:idx].sum(); fraction=(travelled-before)/lengths[idx]
    p=np.asarray(points[idx])+fraction*(np.asarray(points[idx+1])-points[idx])
    return p, float(total-travelled)


def offset_km(point, points):
    """Distance to nearest route segment using a local planar projection."""
    p=np.asarray(point); scale=np.array([111.2,111.2*np.cos(np.radians(p[0]))])
    coords=(np.asarray(points)-p)*scale
    a,b=coords[:-1],coords[1:]; v=b-a
    t=np.clip(-np.sum(a*v,axis=1)/np.sum(v*v,axis=1),0,1)
    return float(np.min(np.linalg.norm(a+t[:,None]*v,axis=1)))


def fleet_snapshot(hour=9, minute=0, weekend=False, rain=False, seed=42):
    if not (0<=hour<=23 and 0<=minute<=59): raise ValueError('Invalid time')
    rng=np.random.default_rng(seed+hour*60+minute+int(weekend)*10000+int(rain)*20000)
    rush=int(7<=hour<=10 or 16<=hour<=19)
    rows=[]
    for route_id,(name,points) in ROUTES.items():
        for j in range(6):
            progress=float((j/6+minute/75+hour/24)%0.96)
            p,remaining=route_position(points,progress)
            traffic=float(np.clip(rng.normal(.25+.38*rush+.12*rain-.12*weekend,.13),.05,.98))
            speed=float(np.clip(45*(1-traffic)+rng.normal(0,3),4,55))
            occ=float(np.clip(rng.normal(32+35*rush-12*weekend+7*rain,13),0,100))
            if rng.random()<.09: p=p+np.array([.008,.009])
            dev=offset_km(p,points)
            rows.append(dict(bus_id=f'{route_id}-B{j+1:02}',route_id=route_id,route_name=name,
              lat=round(float(p[0]),6),lon=round(float(p[1]),6),hour=hour,minute=minute,
              weekend=int(weekend),rain=int(rain),remaining_km=round(remaining,3),speed_kmh=round(speed,2),
              traffic_index=round(traffic,3),occupancy_pct=round(occ,1),deviation_km=round(dev,3)))
    return pd.DataFrame(rows)


def training_data(n=5000, seed=123):
    rng=np.random.default_rng(seed)
    hour=rng.integers(0,24,n); weekend=rng.integers(0,2,n); rain=rng.integers(0,2,n)
    rush=((hour>=7)&(hour<=10))|((hour>=16)&(hour<=19))
    traffic=np.clip(.25+.38*rush+.12*rain-.12*weekend+rng.normal(0,.16,n),.05,.98)
    speed=np.clip(45*(1-traffic)+rng.normal(0,4,n),4,55)
    occ=np.clip(32+35*rush-12*weekend+7*rain+rng.normal(0,15,n),0,100)
    remaining=rng.uniform(.1,14,n)
    # Synthetic targets, not observations: travel time plus modeled stop delay.
    eta=np.maximum(.2,60*remaining/speed+remaining*(.35+.7*traffic+.012*occ)+rng.normal(0,1.4,n))
    next_hour=(hour+1)%24
    next_rush=((next_hour>=7)&(next_hour<=10))|((next_hour>=16)&(next_hour<=19))
    demand=np.clip(32+35*next_rush-12*weekend+7*rain+8*traffic+rng.normal(0,10,n),0,100)
    return pd.DataFrame(dict(hour=hour,weekend=weekend,remaining_km=remaining,speed_kmh=speed,
        traffic_index=traffic,occupancy_pct=occ,rain=rain,eta_minutes=eta,next_hour_occupancy_pct=demand))


def train_models():
    train=training_data(5000,123); test=training_data(1200,456)
    models={}; metrics={}
    for name,features,target in [('eta',FEATURES,'eta_minutes'),('demand',DEMAND_FEATURES,'next_hour_occupancy_pct')]:
        model=RandomForestRegressor(n_estimators=60,max_depth=15,min_samples_leaf=3,random_state=42,n_jobs=1)
        model.fit(train[features],train[target]); pred=model.predict(test[features]); models[name]=model
        baseline=60*test.remaining_km/test.speed_kmh if name=='eta' else np.full(len(test),train[target].mean())
        metrics[name]={'mae':float(mean_absolute_error(test[target],pred)),
          'rmse':float(np.sqrt(mean_squared_error(test[target],pred))),
          'baseline_mae':float(mean_absolute_error(test[target],baseline))}
    return models,metrics


def analyze(frame, models):
    out=frame.copy()
    out['eta_minutes']=models['eta'].predict(out[FEATURES]).clip(0).round(1)
    out['predicted_demand_pct']=models['demand'].predict(out[DEMAND_FEATURES]).clip(0,100).round(1)
    out['congestion']=np.select([out.traffic_index>=.7,out.traffic_index>=.45],['High','Moderate'],default='Low')
    out['route_deviation']=out.deviation_km>=.5
    out['overcrowded']=out.occupancy_pct>=85
    out['alert']=out.apply(lambda r: '; '.join(x for x, flag in [('High congestion',r.congestion=='High'),('Route deviation',r.route_deviation),('High occupancy',r.overcrowded)] if flag) or 'None',axis=1)
    return out
