import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier, RandomForestRegressor
from sklearn.metrics import classification_report, roc_auc_score, mean_absolute_error
from .config import TEST_SIZE, RANDOM_STATE, PROC_DIR

CLS_FEATURES = [
    'MA_10','MA_50','MA_200','RSI_14','MACD','MACD_Signal','MACD_Hist','ATR_14','RealizedVol','Return']

REG_FEATURES = CLS_FEATURES

def train_direction_model(df: pd.DataFrame):
    X = df[CLS_FEATURES]
    y = df['Direction']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=False
    )
    model = GradientBoostingClassifier(random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:,1]
    auc = roc_auc_score(y_test, proba)
    report = classification_report(y_test, (proba>0.5).astype(int), output_dict=True)
    return model, auc, report, X_test.index

def train_vol_model(df: pd.DataFrame):
    X = df[REG_FEATURES]
    y = df['FwdVol_1d']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=False
    )
    model = RandomForestRegressor(random_state=RANDOM_STATE, n_estimators=300, max_depth=6)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, pred)
    return model, mae, pred, X_test.index

def save_predictions(symbol: str, dates, dir_proba, vol_pred):
    df = pd.DataFrame({
        'Date': dates,
        'Direction_Prob': dir_proba,
        'Volatility_Pred': vol_pred
    }).set_index('Date')
    df.to_parquet(PROC_DIR / f"{symbol.replace('-', '_')}_predictions.parquet")
    return df
