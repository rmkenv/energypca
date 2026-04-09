import os
import requests
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
try:
    from lightgbm import LGBMRegressor
    HAS_LIGHTGBM = True
except Exception:
    HAS_LIGHTGBM = False

st.set_page_config(page_title='Energy PCA NOAA MVP', layout='wide')
BASE_URL = 'https://www.ncei.noaa.gov/cdo-web/api/v2'


# ── helpers ──────────────────────────────────────────────────────────────────

def noaa_get(path, params=None, token=None):
    headers = {'token': token} if token else {}
    r = requests.get(f'{BASE_URL}{path}', params=params or {}, headers=headers, timeout=30)
    r.raise_for_status()
    return r.json()


def geocode_city(city: str):
    """Return (lat, lon) for a city name via Nominatim (no key required)."""
    r = requests.get(
        'https://nominatim.openstreetmap.org/search',
        params={'q': city, 'format': 'json', 'limit': 1},
        headers={'User-Agent': 'energy-pca-noaa-mvp/1.0'},
        timeout=10
    )
    r.raise_for_status()
    results = r.json()
    if not results:
        return None, None
    return float(results[0]['lat']), float(results[0]['lon'])


@st.cache_data(show_spinner=False)
def search_stations_by_city(city: str, token: str, radius_deg: float = 0.5):
    """Geocode city → build bounding box → query NOAA /stations with extent."""
    lat, lon = geocode_city(city)
    if lat is None:
        return pd.DataFrame(), None, None
    extent = f'{lat - radius_deg},{lon - radius_deg},{lat + radius_deg},{lon + radius_deg}'
    data = noaa_get('/stations', params={
        'datasetid': 'GHCND',
        'extent': extent,
        'limit': 25,
        'sortfield': 'name',
        'sortorder': 'asc',
    }, token=token)
    rows = data.get('results', [])
    return pd.DataFrame(rows), lat, lon


@st.cache_data(show_spinner=False)
def fetch_daily_temps(station_id, start_date, end_date, token):
    """Fetch daily TMAX/TMIN chunked by year — NOAA CDO limits each request to 1 year."""
    start = pd.Timestamp(start_date)
    end   = pd.Timestamp(end_date)
    chunks = []
    year = start.year
    while True:
        chunk_start = max(start, pd.Timestamp(f'{year}-01-01'))
        chunk_end   = min(end,   pd.Timestamp(f'{year}-12-31'))
        if chunk_start > end:
            break
        params = {
            'datasetid':  'GHCND',
            'stationid':  station_id,
            'startdate':  chunk_start.strftime('%Y-%m-%d'),
            'enddate':    chunk_end.strftime('%Y-%m-%d'),
            'datatypeid': ['TMAX', 'TMIN'],
            'units':      'standard',
            'limit':      1000
        }
        raw = noaa_get('/data', params=params, token=token)
        results = raw.get('results', [])
        if results:
            chunks.append(pd.DataFrame(results))
        year += 1
        if year > end.year:
            break
    if not chunks:
        return pd.DataFrame()
    df = pd.concat(chunks, ignore_index=True)
    df['date'] = pd.to_datetime(df['date']).dt.floor('D')
    piv = df.pivot_table(index='date', columns='datatype', values='value', aggfunc='first').reset_index()
    piv.columns.name = None
    if 'TMAX' not in piv.columns or 'TMIN' not in piv.columns:
        return pd.DataFrame()
    piv['temp_mean'] = (piv['TMAX'] + piv['TMIN']) / 2.0
    return piv.sort_values('date').reset_index(drop=True)


# ── processing ────────────────────────────────────────────────────────────────

def add_degree_days(df, base_temp=65):
    out = df.copy()
    out['hdd'] = np.clip(base_temp - out['temp_mean'], 0, None)
    out['cdd'] = np.clip(out['temp_mean'] - base_temp, 0, None)
    out['hdd_3d'] = out['hdd'].rolling(3, min_periods=1).mean()
    out['cdd_3d'] = out['cdd'].rolling(3, min_periods=1).mean()
    out['hdd_7d'] = out['hdd'].rolling(7, min_periods=1).mean()
    out['cdd_7d'] = out['cdd'].rolling(7, min_periods=1).mean()
    return out


def add_toy_spread(df, seed=42):
    rng = np.random.default_rng(seed)
    out = df.copy()
    out['spread'] = 0.08 * out['hdd'] - 0.06 * out['cdd'] + rng.normal(0, 1.5, len(out))
    return out


def fit_pca(df):
    feature_cols = ['hdd', 'cdd', 'hdd_3d', 'cdd_3d', 'hdd_7d', 'cdd_7d', 'temp_mean']
    X = df[feature_cols].copy()
    Xs = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2)
    pcs = pca.fit_transform(Xs)
    out = df.copy()
    out['PC1'] = pcs[:, 0]
    out['PC2'] = pcs[:, 1]
    loadings = pd.DataFrame(pca.components_.T, index=feature_cols, columns=['PC1', 'PC2'])
    return out, loadings, pca.explained_variance_ratio_


def simple_backtest(df, threshold=1.0):
    out = df.copy()
    z = (out['PC1'] - out['PC1'].mean()) / out['PC1'].std(ddof=0)
    out['pc1_z'] = z
    out['position'] = np.where(z > threshold, -1, np.where(z < -threshold, 1, 0))
    out['pnl'] = out['position'].shift(1).fillna(0) * out['spread']
    out['cum_pnl'] = out['pnl'].cumsum()
    return out


def build_forecast_features(df):
    out = df.copy()
    out['pc1_lag1'] = out['PC1'].shift(1)
    out['pc2_lag1'] = out['PC2'].shift(1)
    out['hdd_lag1'] = out['hdd'].shift(1)
    out['cdd_lag1'] = out['cdd'].shift(1)
    out['hdd_lag7'] = out['hdd'].shift(7)
    out['cdd_lag7'] = out['cdd'].shift(7)
    out['month_sin'] = np.sin(2 * np.pi * out['date'].dt.dayofyear / 365.25)
    out['month_cos'] = np.cos(2 * np.pi * out['date'].dt.dayofyear / 365.25)
    return out


def fit_forecast_model(df, target='hdd', horizon=7, model_type='linear'):
    d = build_forecast_features(df)
    d[f'{target}_future'] = d[target].shift(-horizon)
    feats = ['pc1_lag1', 'pc2_lag1', 'hdd_lag1', 'cdd_lag1', 'hdd_lag7', 'cdd_lag7', 'month_sin', 'month_cos']
    model_df = d.dropna(subset=feats + [f'{target}_future']).copy()
    if len(model_df) < 30:
        return None, None, None, None
    split = int(len(model_df) * 0.8)
    train, test = model_df.iloc[:split], model_df.iloc[split:]
    X_train, y_train = train[feats], train[f'{target}_future']
    X_test, y_test = test[feats], test[f'{target}_future']
    if model_type == 'lightgbm' and HAS_LIGHTGBM:
        model = LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31,
                              subsample=0.9, colsample_bytree=0.9, random_state=42)
        model.fit(X_train, y_train)
        coef = pd.DataFrame({'feature': feats, 'importance': model.feature_importances_}).sort_values('importance', ascending=False)
    else:
        model = LinearRegression()
        model.fit(X_train, y_train)
        coef = pd.DataFrame({'feature': feats, 'coefficient': model.coef_}).sort_values('coefficient', key=np.abs, ascending=False)
    test = test.copy()
    test['forecast'] = model.predict(X_test)
    mae = np.mean(np.abs(test['forecast'] - y_test))
    rmse = np.sqrt(np.mean((test['forecast'] - y_test) ** 2))
    return test, mae, rmse, coef


# ── UI ────────────────────────────────────────────────────────────────────────

st.title('Energy PCA NOAA MVP')
st.caption('Search NOAA stations by city → fetch daily TMAX/TMIN → HDD/CDD → PCA factors → degree-day forecast.')

with st.sidebar:
    st.header('NOAA setup')
    token_default = os.getenv('NOAA_TOKEN', '')
    token = st.text_input('NOAA CDO token', value=token_default, type='password',
                          help='Free token at https://www.ncdc.noaa.gov/cdo-web/token')

    st.markdown('---')
    st.header('Station search')
    city_query = st.text_input('City name', value='Baltimore, MD')
    search_radius = st.slider('Search radius (degrees)', 0.1, 2.0, 0.5, 0.1)

    start_date = st.date_input('Start date', value=pd.Timestamp('2024-01-01'))
    end_date   = st.date_input('End date',   value=pd.Timestamp('2025-12-31'))
    base_temp  = st.slider('Base temperature (°F)', 50, 75, 65)
    threshold  = st.slider('PC1 z-score threshold', 0.5, 2.5, 1.0, 0.1)

    st.markdown('---')
    forecast_target  = st.selectbox('Forecast target', ['hdd', 'cdd'])
    forecast_horizon = st.slider('Forecast horizon (days ahead)', 1, 14, 7)
    forecast_model   = st.selectbox('Forecast model', ['linear', 'lightgbm'])

if not token:
    st.warning('Enter a NOAA CDO API token in the sidebar.')
    st.stop()

# ── station search ────────────────────────────────────────────────────────────
with st.spinner(f'Geocoding "{city_query}" and searching NOAA stations...'):
    try:
        stations, city_lat, city_lon = search_stations_by_city(city_query, token, search_radius)
    except Exception as e:
        st.error(f'Station search failed: {e}')
        st.stop()

if stations.empty:
    st.warning(f'No GHCND stations found within {search_radius}° of "{city_query}". Try increasing the search radius.')
    st.stop()

station_options = {
    f"{row['name']}  —  {row['id']}": row['id']
    for _, row in stations[['name', 'id']].drop_duplicates().iterrows()
}
station_label = st.selectbox(
    f'📍 {len(stations)} stations found near {city_query}',
    list(station_options.keys())
)
station_id = station_options[station_label]

# ── data fetch ────────────────────────────────────────────────────────────────
try:
    with st.spinner('Fetching daily temperature records...'):
        raw = fetch_daily_temps(station_id, str(start_date), str(end_date), token)
except requests.exceptions.HTTPError as e:
    st.error(f'NOAA data fetch error: {e}')
    st.stop()
except Exception as e:
    st.error(f'Unexpected error: {e}')
    st.stop()

if raw.empty:
    st.info('No TMAX/TMIN records returned. Try a shorter date range (max 1,000 records per call) or a different station.')
    st.stop()

df     = add_degree_days(raw, base_temp=base_temp)
df     = add_toy_spread(df)
pca_df, loadings, explained = fit_pca(df)
res    = simple_backtest(pca_df, threshold=threshold)
forecast_df, mae, rmse, coef = fit_forecast_model(
    pca_df, target=forecast_target, horizon=forecast_horizon, model_type=forecast_model)

# ── KPIs ──────────────────────────────────────────────────────────────────────
k1, k2, k3, k4 = st.columns(4)
k1.metric('Rows', f'{len(res)}')
k2.metric('PC1 variance', f'{explained[0]:.1%}')
k3.metric('PC1+PC2 variance', f'{explained.sum():.1%}')
k4.metric('Toy total PnL', f'${res["cum_pnl"].iloc[-1]:.2f}')

# ── charts ────────────────────────────────────────────────────────────────────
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

# ── forecast ──────────────────────────────────────────────────────────────────
st.subheader('Degree-day forecast')
if forecast_model == 'lightgbm' and not HAS_LIGHTGBM:
    st.warning('LightGBM not installed. Run `pip install lightgbm` or switch to linear.')
elif forecast_df is None:
    st.info('Not enough history — use a longer date range.')
else:
    f1, f2 = st.columns(2)
    f1.metric('Forecast MAE', f'{mae:.2f}')
    f2.metric('Forecast RMSE', f'{rmse:.2f}')
    actual_col = f'{forecast_target}_future'
    figf = px.line(forecast_df, x='date', y=[actual_col, 'forecast'],
                   title=f'{forecast_target.upper()} {forecast_horizon}-day ahead forecast ({forecast_model})')
    st.plotly_chart(figf, use_container_width=True)
    if 'coefficient' in coef.columns:
        st.dataframe(coef.style.format({'coefficient': '{:.4f}'}), use_container_width=True)
    else:
        st.dataframe(coef, use_container_width=True)

# ── data table ────────────────────────────────────────────────────────────────
st.subheader('Daily output')
show_cols = ['date', 'TMIN', 'TMAX', 'temp_mean', 'hdd', 'cdd',
             'spread', 'PC1', 'PC2', 'position', 'pnl', 'cum_pnl']
st.dataframe(res[show_cols].round(3), use_container_width=True, height=320)
st.download_button('Download output CSV', res.to_csv(index=False).encode('utf-8'),
                   'energy_pca_noaa_mvp_results.csv', 'text/csv')
