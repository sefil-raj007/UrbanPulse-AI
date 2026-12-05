import pandas as pd
import streamlit as st
from urbanpulse import ROUTES, fleet_snapshot, train_models, analyze

st.set_page_config(page_title='UrbanPulse AI',page_icon='🚌',layout='wide')
st.title('UrbanPulse AI')
st.caption('Mobile urban intelligence • Public transport fleet analytics • SIH concept prototype')
st.warning('Simulation mode: all routes, vehicle locations, traffic, occupancy and training targets are synthetic. No live GPS or camera connection.')

@st.cache_resource
def load_models():
    return train_models()

models,metrics=load_models()
with st.sidebar:
    st.header('Simulation controls')
    hour=st.slider('Hour of day',0,23,9)
    minute=st.slider('Minute',0,59,0)
    weekend=st.checkbox('Weekend')
    rain=st.checkbox('Rainy conditions')
    seed=st.number_input('Scenario seed',min_value=0,max_value=99999,value=42,step=1)
    selected=st.multiselect('Routes',list(ROUTES),default=list(ROUTES))

fleet=analyze(fleet_snapshot(hour,minute,weekend,rain,int(seed)),models)
fleet=fleet[fleet.route_id.isin(selected)]
if fleet.empty:
    st.info('Select at least one route to see the dashboard.'); st.stop()
alerts=fleet[fleet.alert!='None']
c1,c2,c3,c4=st.columns(4)
c1.metric('Tracked buses',len(fleet)); c2.metric('Average speed',f'{fleet.speed_kmh.mean():.1f} km/h')
c3.metric('High congestion',int((fleet.congestion=='High').sum())); c4.metric('Buses with alerts',len(alerts))
map_tab, route_tab, alerts_tab, ml_tab=st.tabs(['Fleet map','Route intelligence','Alerts','Model evaluation'])
with map_tab:
    st.subheader(f'Simulated fleet • {hour:02}:{minute:02}')
    colors={'High':'#DC2626','Moderate':'#F59E0B','Low':'#16A34A'}
    map_data=fleet.assign(color=fleet.congestion.map(colors))
    st.map(map_data,latitude='lat',longitude='lon',color='color',size=90,zoom=10)
    st.caption('Green: low congestion · Amber: moderate · Red: high. Map tiles require internet access.')
    bus=st.selectbox('Inspect a bus',fleet.bus_id.tolist())
    row=fleet.loc[fleet.bus_id==bus].iloc[0]
    a,b,c=st.columns(3); a.metric('ETA to route end',f'{row.eta_minutes:.1f} min'); b.metric('Occupancy',f'{row.occupancy_pct:.1f}%'); c.metric('Distance to route',f'{row.deviation_km:.2f} km')
    st.write(f'Route: {row.route_name} | Alerts: {row.alert}')
    st.dataframe(fleet[['bus_id','route_name','speed_kmh','eta_minutes','occupancy_pct','congestion','alert']],hide_index=True,use_container_width=True)
with route_tab:
    summary=fleet.groupby('route_name').agg(buses=('bus_id','count'),avg_speed=('speed_kmh','mean'),avg_traffic=('traffic_index','mean'),avg_eta=('eta_minutes','mean'),avg_occupancy=('occupancy_pct','mean'),next_hour_demand=('predicted_demand_pct','mean')).round(2)
    st.dataframe(summary,use_container_width=True)
    st.subheader('Route congestion index (0–1)'); st.bar_chart(summary.avg_traffic)
    st.subheader('Current vs predicted occupancy (%)'); st.bar_chart(summary[['avg_occupancy','next_hour_demand']])
    st.caption('Predicted demand is a synthetic next-hour occupancy proxy, not a passenger count.')
with alerts_tab:
    st.subheader('Fleet anomaly alerts')
    if alerts.empty: st.success('No alerts in this snapshot.')
    else: st.dataframe(alerts[['bus_id','route_name','alert','deviation_km','occupancy_pct','traffic_index']],hide_index=True,use_container_width=True)
    st.markdown('**Rules:** high congestion ≥ 0.70; route deviation ≥ 0.5 km; high occupancy ≥ 85%. Review alerts before taking action.')
with ml_tab:
    st.subheader('Random Forest regression • synthetic holdout')
    st.dataframe(pd.DataFrame(metrics).T.rename_axis('model'),use_container_width=True)
    st.caption('ETA errors are minutes; demand errors are percentage points. Separate seeded test data, not real-world validation. Baselines: distance/speed for ETA; mean training demand for occupancy.')
    st.write('5,000 synthetic training rows and 1,200 independently generated synthetic test rows.')
st.download_button('Download fleet report (CSV)',fleet.to_csv(index=False).encode('utf-8'),file_name='urbanpulse_report.csv',mime='text/csv')
