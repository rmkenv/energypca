import os
import requests
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title='Energy PCA NOAA MVP', layout='wide')

BASE_URL = 'https://www.ncei.noaa.gov/cdo-web/api/v2'


def noaa_get(path, params=None, token=None):
    headers = {'token': token} if token else {}
    r = requests.get(f'{BASE_URL}{path}', params=params or {}, headers=headers, timeout=30)
    r.raise_for_status()
    return r.json()


@st.cache_data(show_spinner=False)
def find_stations(query, token):
    data = noaa_get('/stations', params={'datasetid': 'GHCND', 'limit': 10, 'sortfield': 'name', 'sortorder': 'asc', 'locationid': 'FIPS:37'}, token=token)
    rows = data.get('results', [])
    if query:
        q = query.lower()
        rows = [r for r in rows if q in r.get('name', '').lower() or q in r.get('id', '').lower()]
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def fetch_daily_temps(station_id, start_date, end_date, token):
    params = {
        'datasetid': 'GHCND',
        'stationid': station_id,
        'startdate': start_date,
        'enddate': end_date,
        'datatypeid': ['TMAX', 'TMIN'],
        'units': 'standard',
        'limit': 1000
    }
    raw = noaa_get('/data', params=params, token=token)
    df = pd.DataFrame(raw.get('results', []))
    if df.empty:
        return df
    df['date'] = pd.to_datetime(df['date']).dt.floor('D')
    piv = df.pivot_table(index='date', columns='datatype', values='value', aggfunc='first').reset_index()
    piv.columns.name = None
    if 'TMAX' not in piv.columns or 'TMIN' not in piv.columns:
        return pd.DataFrame()
    piv['temp_mean'] = (piv['TMAX'] + piv['TMIN']) / 2.0
    return piv.sort_values('date').reset_index(drop=True)


def add_degree_days(df, base_temp=65):
    out = df.copy()
    out['hdd'] = np.clip(base_temp - out['temp_mean'], 0, None)
    out['cdd'] = np.clip(out['temp_mean'] - base_temp, 0, None)
    out['hdd_3d'] = out['hdd'].rolling(3, min_periods=1).mean()
    out['cdd_3d'] = out['cdd'].rolling(3, min_periods=1).mean()
    return out


def add_toy_spread(df, seed=42):
    rng = np.random.default_rng(seed)
    out = df.copy()
    out['spread'] = 0.08 * out['hdd'] - 0.06 * out['cdd'] + rng.normal(0, 1.5, len(out))
    return out


def run_pca(df):
    X = df[['hdd', 'cdd', 'hdd_3d', 'cdd_3d', 'temp_mean']].copy()
    Xs = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2)
    pcs = pca.fit_transform(Xs)
    out = df.copy()
    out['PC1'] = pcs[:, 0]
    out['PC2'] = pcs[:, 1]
    loadings = pd.DataFrame(pca.components_.T, index=X.columns, columns=['PC1', 'PC2'])
    return out, loadings, pca.explained_variance_ratio_


def simple_backtest(df, threshold=1.0):
    out = df.copy()
    z = (out['PC1'] - out['PC1'].mean()) / out['PC1'].std(ddof=0)
    out['pc1_z'] = z
    out['position'] = np.where(z > threshold, -1, np.where(z < -threshold, 1, 0))
    out['pnl'] = out['position'].shift(1).fillna(0) * out['spread']
    out['cum_pnl'] = out['pnl'].cumsum()
    return out


st.title('Energy PCA NOAA MVP')
st.caption('Simple MVP: pull NOAA daily temperatures for one station, derive HDD/CDD, run PCA, and test a toy spread signal.')

with st.sidebar:
    st.header('NOAA setup')
    token_default = os.getenv('NOAA_TOKEN', '')
    token = st.text_input('NOAA CDO token', value=token_default, type='password', help='Request from NOAA Climate Data Online.')
    station_query = st.text_input('Station search', value='MANTEO')
    start_date = st.date_input('Start date', value=pd.Timestamp('2025-01-01'))
    end_date = st.date_input('End date', value=pd.Timestamp('2025-12-31'))
    base_temp = st.slider('Base temperature (°F)', 50, 75, 65)
    threshold = st.slider('PC1 z-score threshold', 0.5, 2.5, 1.0, 0.1)

if not token:
    st.warning('Enter a NOAA CDO API token to use this app.')
    st.stop()

try:
    stations = find_stations(station_query, token)
except Exception as e:
    st.error(f'Could not load stations: {e}')
    st.stop()

if stations.empty:
    st.info('No matching stations found. Try another search term.')
    st.stop()

station_options = {
    f"{row['name']} ({row['id']})": row['id']
    for _, row in stations[['name', 'id']].drop_duplicates().iterrows()
}
station_label = st.selectbox('Choose station', list(station_options.keys()))
station_id = station_options[station_label]

try:
    raw = fetch_daily_temps(station_id, str(start_date), str(end_date), token)
except Exception as e:
    st.error(f'Could not fetch station data: {e}')
    st.stop()

if raw.empty:
    st.info('No daily TMAX/TMIN data returned for that station and date range.')
    st.stop()

df = add_degree_days(raw, base_temp=base_temp)
df = add_toy_spread(df)
pca_df, loadings, explained = run_pca(df)
res = simple_backtest(pca_df, threshold=threshold)

k1, k2, k3, k4 = st.columns(4)
k1.metric('Rows', f'{len(res)}')
k2.metric('PC1 variance', f'{explained[0]:.1%}')
k3.metric('PC1+PC2 variance', f'{explained.sum():.1%}')
k4.metric('Toy total PnL', f'${res["cum_pnl"].iloc[-1]:.2f}')

fig1 = px.line(res, x='date', y=['TMIN', 'TMAX', 'temp_mean'], title='Daily temperatures')
fig2 = px.line(res, x='date', y=['hdd', 'cdd'], title='Derived HDD and CDD')
fig3 = px.scatter(res, x='PC1', y='PC2', color='spread', hover_data=['date'], title='PCA factor space')
fig4 = px.line(res, x='date', y='cum_pnl', title='Toy cumulative PnL')

st.plotly_chart(fig1, use_container_width=True)
st.plotly_chart(fig2, use_container_width=True)
col1, col2 = st.columns(2)
with col1:
    st.plotly_chart(fig3, use_container_width=True)
with col2:
    st.plotly_chart(fig4, use_container_width=True)

st.subheader('PCA loadings')
st.dataframe(loadings.style.format('{:.3f}'), use_container_width=True)

st.subheader('Daily output')
st.dataframe(res[['date', 'TMIN', 'TMAX', 'temp_mean', 'hdd', 'cdd', 'spread', 'PC1', 'PC2', 'position', 'pnl', 'cum_pnl']].round(3), use_container_width=True, height=320)

st.download_button('Download output CSV', res.to_csv(index=False).encode('utf-8'), 'energy_pca_noaa_mvp_results.csv', 'text/csv')
