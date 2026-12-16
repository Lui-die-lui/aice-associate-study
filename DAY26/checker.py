"""DAY26 채점기. 노트북에서 check(문항번호)로 부릅니다. (풀이 전에 열면 정답이 보여요!)"""
from pathlib import Path
import __main__
import numpy as np
import pandas as pd
import matplotlib.figure as _mf

_DIR = Path(__file__).resolve().parent
_MODEL_FILE = "best_delivery_model.keras"
_POINTS = {1: 4, 2: 5, 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5, 9: 5, 10: 5, 11: 5, 12: 5,
           13: 6, 14: 6, 15: 11, 16: 7, 17: 5, 18: 6}
_passed = {}

# plt.show() 이후에도 그래프를 채점할 수 있도록 최근에 만든 figure를 기억해 둔다.
_figs = []
if not hasattr(_mf.Figure, "_day26_init"):
    _mf.Figure._day26_init = _mf.Figure.__init__


def _remember(self, *args, **kwargs):
    _mf.Figure._day26_init(self, *args, **kwargs)
    _figs.append(self)
    del _figs[:-30]


_mf.Figure.__init__ = _remember


class Wrong(Exception):
    pass


def need(ok, msg):
    if not ok:
        raise Wrong(msg)


def get(name):
    if name not in vars(__main__):
        raise Wrong(f"변수 `{name}` 이(가) 없어요. 답안 셀을 실행했는지, 변수명이 정확한지 확인하세요.")
    return vars(__main__)[name]


def num(name, expected, tol=1e-6, traps=()):
    v = get(name)
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise Wrong(f"`{name}` 은(는) 숫자 하나여야 해요. 지금은 {type(v).__name__} 입니다.")
    if abs(v - float(expected)) <= tol:
        return
    for value, msg in traps:
        if abs(v - float(value)) <= tol:
            raise Wrong(f"`{name}`: {msg}")
    raise Wrong(f"`{name}` 값이 달라요. (내 값: {v:g})")


def same_col(a, b):
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    if not np.array_equal(a.isna().to_numpy(), b.isna().to_numpy()):
        return False
    ok = ~b.isna().to_numpy()
    if pd.api.types.is_numeric_dtype(b):
        if not pd.api.types.is_numeric_dtype(a):
            return False
        return np.allclose(a[ok].astype(float), b[ok].astype(float))
    return a[ok].astype(str).tolist() == b[ok].astype(str).tolist()


def frame(name, ref):
    d = get(name)
    need(isinstance(d, pd.DataFrame), f"`{name}` 은(는) DataFrame이어야 해요. 지금은 {type(d).__name__} 입니다."
         + (" inplace=True의 결과를 변수에 저장하면 None이 됩니다." if d is None else ""))
    missing = [c for c in ref.columns if c not in d.columns]
    extra = [c for c in d.columns if c not in ref.columns]
    need(not missing, f"`{name}` 에 있어야 할 컬럼이 없어요: {missing}")
    need(not extra, f"`{name}` 에 남아 있으면 안 되는 컬럼이 있어요: {extra}")
    need(len(d) == len(ref), f"`{name}` 의 행 수가 달라요. (내 행 수: {len(d)}) 행을 지우는 조건을 확인하세요.")
    bad = [c for c in ref.columns if not same_col(d[c], ref[c])]
    need(not bad, f"`{name}` 의 컬럼 값이나 자료형이 달라요: {bad}")
    return d


_cache = {}


def ref():
    """정답 파이프라인. 사용자의 변수와 무관하게 원본 CSV에서 계산한다."""
    if _cache:
        return _cache
    r = _cache
    orders = pd.read_csv(_DIR / "delivery_orders.csv")
    couriers = pd.read_csv(_DIR / "courier_info.csv")
    df = pd.merge(orders, couriers, how="left", on="courier_id")
    r.update(orders=orders, couriers=couriers, df=df)
    clean = df.drop_duplicates().reset_index(drop=True).replace("-", np.nan)
    r["df_clean"] = clean
    n = clean.copy()
    n["delivery_fee"] = pd.to_numeric(
        n["delivery_fee"].str.replace(",", "", regex=False).str.replace("원", "", regex=False), errors="coerce")
    r["df_num"] = n
    f = n.dropna(subset=["package_type", "delayed"]).copy()
    f["region"] = f["region"].fillna(f["region"].mode()[0])
    for c in ["distance_km", "delivery_fee"]:
        f[c] = f[c].fillna(f[c].median())
    f["courier_rating"] = f["courier_rating"].fillna(f["courier_rating"].mean())
    r["df_fill"] = f
    o = f[f["traffic_index"] < 900].copy()
    q1, q3 = o["delivery_fee"].quantile([0.25, 0.75])
    lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    r["n_iqr"] = int(((o["delivery_fee"] < lo) | (o["delivery_fee"] > hi)).sum())
    r["hi"], r["lo"] = hi, lo
    o["delivery_fee"] = o["delivery_fee"].clip(lo, hi)
    r["df_out"] = o
    t = o.copy()
    od = pd.to_datetime(t["order_date"], format="%d/%m/%Y")
    t["order_month"] = od.dt.month
    t["order_weekday"] = od.dt.dayofweek
    t["is_weekend"] = (od.dt.dayofweek >= 5).astype(int)
    t["career_days"] = (od - pd.to_datetime(t["join_date"])).dt.days
    r["df_date"] = t.drop(columns=["order_date", "join_date"])
    e = r["df_date"].copy()
    e.loc[e["package_type"].isin(["Document", "Envelope"]), "package_type"] = "Paper"
    e["vehicle_type"] = e["vehicle_type"].map({"Motorcycle": 0, "Truck": 1, "Van": 2})
    e["delayed"] = e["delayed"].map({"N": 0, "Y": 1})
    r["df_enc"] = e
    r["df_preset"] = pd.get_dummies(e.drop(columns=["order_id", "courier_id"]),
                                    columns=["region", "package_type", "weather"], drop_first=True, dtype=int)
    return r


def recent_figure(test):
    """같은 종류의 그래프 중 가장 최근 것을 채점한다. (첫 조건에서 떨어지면 다른 종류로 보고 건너뛴다)"""
    other = None
    for fig in reversed(_figs):
        if not any(a.has_data() for a in fig.axes):
            continue
        try:
            test(fig)
            return
        except Wrong as w:
            if getattr(w, "stage", 0) > 0:
                raise
            other = other or w
    raise other or Wrong("그려진 그래프를 찾지 못했어요. 답안 셀을 실행했는지 확인하세요.")


def saved_model():
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")
    return tf.keras.models.load_model(_MODEL_FILE)


def staged(checks):
    for i, (ok, msg) in enumerate(checks):
        if not ok():
            w = Wrong(msg)
            w.stage = i
            raise w


def legend_texts(ax):
    lg = ax.get_legend()
    return [t.get_text() for t in lg.get_texts()] if lg else []


# ---------------------------------------------------------------- 문항별 채점
def q1():
    r = ref()
    for alias, real in [("pd", "pandas"), ("np", "numpy"), ("sns", "seaborn"), ("plt", "matplotlib.pyplot")]:
        need(getattr(get(alias), "__name__", "") == real, f"`{alias}` 별칭이 {real}을 가리키지 않아요.")
    frame("orders", r["orders"])
    frame("couriers", r["couriers"])
    d = get("df")
    if isinstance(d, pd.DataFrame) and len(d) > len(r["df"]):
        raise Wrong("배송 기록이 없는 기사까지 들어왔어요. how 옵션을 확인하세요.")
    frame("df", r["df"])
    num("답안01", len(r["df"]))


def q2():
    d = ref()["df"]
    p = d["delayed"].value_counts(normalize=True)["Y"]
    num("답안02_1", round(p * 100, 2), 1e-6, [
        (round(p, 2), "비율(0~1)이에요. 퍼센트(0~100)로 바꾸세요."),
        (round(p, 4), "비율(0~1)이에요. 퍼센트(0~100)로 바꾸세요."),
        (round((d["delayed"] == "Y").mean() * 100, 2), "결측치가 분모에 포함됐어요. value_counts(normalize=True)는 결측을 빼고 계산합니다."),
        (p * 100, "소수 둘째 자리까지 반올림하세요."),
        (round((1 - p) * 100, 2), "N의 비율이에요.")])
    s = d.groupby("weather")[["distance_km", "traffic_index"]].mean()
    u = get("weather_summary")
    need(isinstance(u, pd.DataFrame), "`weather_summary` 는 DataFrame이어야 해요. 컬럼 여러 개는 대괄호를 두 번 씁니다.")
    if "weather" in u.columns:
        u = u.set_index("weather")
    need(set(u.columns) == set(s.columns) and set(u.index) == set(s.index), "`weather_summary` 의 그룹 기준이나 컬럼이 달라요.")
    need(np.allclose(u.loc[s.index, s.columns].astype(float), s), "`weather_summary` 의 값이 달라요. 평균(mean)인지, 반올림하지 않았는지 확인하세요.")
    need(str(get("답안02_2")) == s["traffic_index"].idxmax(), "`답안02_2` 가 달라요. idxmax()는 가장 큰 값의 '인덱스 이름'을 돌려줍니다.")


def q3():
    d = ref()["df"]

    def count(fig):
        a = fig.axes[0]
        hs = sorted(round(p.get_height()) for p in a.patches if p.get_height() > 0)
        exp = sorted(d.groupby(["weather", "delayed"]).size().tolist())
        staged([
            (lambda: a.get_xlabel() == "weather", "[3-1] x축이 weather인 countplot을 찾지 못했어요."),
            (lambda: sorted(legend_texts(a)) == ["N", "Y"], "[3-1] hue로 delayed를 구분하세요."),
            (lambda: hs == exp, "[3-1] 막대 높이가 달라요. df로 countplot을 그렸는지 확인하세요."),
            (lambda: a.get_title() == "Delay by Weather", "[3-1] 제목이 달라요. 제목은 plt.show()보다 먼저 지정해야 합니다."),
        ])

    def joint(fig):
        a = fig.axes[0]
        staged([
            (lambda: len(fig.axes) >= 3, "[3-2] jointplot을 찾지 못했어요. (가운데 산점도 + 위/오른쪽 분포)"),
            (lambda: a.get_xlabel() == "distance_km" and a.get_ylabel() == "traffic_index", "[3-2] jointplot의 x, y축을 확인하세요."),
            (lambda: len(a.collections) > 0, "[3-2] 가운데 그래프에 점이 없어요."),
        ])
    recent_figure(count)
    recent_figure(joint)
    num("답안03", 999)


def q4():
    r = ref()
    d = get("df_clean")
    if isinstance(d, pd.DataFrame) and len(d) == len(r["df"]):
        raise Wrong("중복 행이 남아 있어요. drop_duplicates() 결과를 변수에 다시 저장했나요?")
    if isinstance(d, pd.DataFrame) and "region" in d and (d["region"] == "-").any():
        raise Wrong("'-' 가 남아 있어요. 셀 값 전체를 바꾸는 replace()를 쓰고, 결과를 다시 저장하세요.")
    d = frame("df_clean", r["df_clean"])
    need(list(d.index) == list(range(len(d))), "인덱스가 0부터 이어지지 않아요. reset_index(drop=True)를 쓰세요.")
    num("답안04", r["df_clean"].isna().sum().sum(), traps=[
        (r["df"].drop_duplicates().isna().sum().sum(), "'-'를 결측치로 바꾸기 전에 센 값이에요."),
        (r["df_clean"].isna().any(axis=1).sum(), "결측이 있는 '행'의 수예요. 문제는 전체 결측치 '개수'입니다.")])


def q5():
    r = ref()
    d = get("df_num")
    if isinstance(d, pd.DataFrame) and "delivery_fee" in d:
        need(pd.api.types.is_numeric_dtype(d["delivery_fee"]), "`delivery_fee` 가 아직 문자열이에요. 숫자로 바꾼 결과를 컬럼에 저장했나요?")
        need(not d["delivery_fee"].isna().all(), "모두 NaN이 됐어요. 쉼표와 '원'을 먼저 지우세요. (.str.replace)")
        if d["delivery_fee"].isna().sum() > r["df_num"]["delivery_fee"].isna().sum():
            raise Wrong("NaN이 너무 많아요. 쉼표와 '원'을 모두 지운 다음 숫자로 바꾸세요.")
    frame("df_num", r["df_num"])
    num("답안05", r["df_num"]["delivery_fee"].isna().sum())


def q6():
    r = ref()
    d = get("df_fill")
    if isinstance(d, pd.DataFrame) and len(d) == len(r["df_num"].dropna()):
        raise Wrong("결측이 있는 행을 모두 지웠어요. dropna(subset=[...])로 지정한 컬럼만 보세요.")
    if isinstance(d, pd.DataFrame) and d.isna().sum().sum():
        left = d.columns[d.isna().any()].tolist()
        raise Wrong(f"아직 결측치가 남은 컬럼이 있어요: {left} (mode()는 Series라서 [0]이 필요합니다)")
    frame("df_fill", r["df_fill"])
    num("답안06", len(r["df_num"]) - len(r["df_fill"]))


def q7():
    r = ref()
    num("답안07_1", (r["df_fill"]["traffic_index"] >= 900).sum())
    num("답안07_2", r["n_iqr"], traps=[(0, "clip 하기 '전에' 세어야 해요.")])
    d = get("df_out")
    if isinstance(d, pd.DataFrame) and "delivery_fee" in d and len(d) < len(r["df_out"]):
        raise Wrong("행이 너무 많이 지워졌어요. 배송료 이상치는 삭제하지 않고 경계값으로 바꿉니다.")
    if isinstance(d, pd.DataFrame) and "delivery_fee" in d and len(d) == len(r["df_out"]):
        need(d["delivery_fee"].max() <= r["hi"] + 1e-6, "상한보다 큰 배송료가 남아 있거나 상한 계산이 달라요. (이상 행 삭제 → Q1, Q3 계산 순서)")
    frame("df_out", r["df_out"])


def q8():
    r = ref()
    d = get("df_date")
    if isinstance(d, pd.DataFrame) and "career_days" in d and len(d) == len(r["df_date"]):
        if same_col(d["career_days"], -r["df_date"]["career_days"]):
            raise Wrong("career_days의 부호가 반대예요. 주문일 - 입사일 순서로 빼세요.")
        need(pd.api.types.is_numeric_dtype(d["career_days"]), "career_days가 숫자가 아니에요. 날짜 차이에는 .dt.days가 필요합니다.")
    if isinstance(d, pd.DataFrame) and "is_weekend" in d:
        need(not pd.api.types.is_bool_dtype(d["is_weekend"]), "is_weekend가 True/False예요. 정수 0/1로 바꾸세요.")
    frame("df_date", r["df_date"])
    exp = r["df_date"].groupby("order_month")["delivery_fee"].mean()
    num("답안08", exp.idxmax(), traps=[(exp.max(), "평균값이에요. 문제는 '몇 월'인지입니다.")])


def q9():
    from sklearn.preprocessing import LabelEncoder
    r = ref()
    lv, lt = get("le_vehicle"), get("le_target")
    need(isinstance(lv, LabelEncoder) and isinstance(lt, LabelEncoder), "`le_vehicle`, `le_target` 은 LabelEncoder 객체여야 해요.")
    need(lv is not lt, "두 인코더가 같은 객체예요. 다시 fit하면 앞의 대응표가 사라지니 LabelEncoder()를 따로 만드세요.")
    need(hasattr(lv, "classes_") and hasattr(lt, "classes_"), "아직 fit하지 않은 인코더가 있어요.")
    need(list(lt.classes_) == ["N", "Y"], f"`le_target` 의 대응표가 달라요: {list(lt.classes_)} (이미 숫자로 바뀐 컬럼에 다시 fit했나요?)")
    need(list(lv.classes_) == ["Motorcycle", "Truck", "Van"], f"`le_vehicle` 의 대응표가 달라요: {list(lv.classes_)}")
    frame("df_enc", r["df_enc"])
    num("답안09", 2)


def q10():
    r = ref()
    d = get("df_preset")
    if isinstance(d, pd.DataFrame):
        ids = [c for c in ["order_id", "courier_id"] if c in d.columns]
        need(not ids, f"식별자 컬럼이 남아 있어요: {ids}")
        need(not any(str(c).startswith(("order_id_", "courier_id_")) for c in d.columns), "식별자까지 원-핫 인코딩됐어요. 먼저 삭제하세요.")
        need("region_Busan" not in d.columns, "첫 번째 범주가 남아 있어요. drop_first 옵션을 확인하세요.")
        bools = d.select_dtypes("bool").columns.tolist()
        need(not bools, "True/False로 만들어졌어요. dtype 옵션을 확인하세요.")
    frame("df_preset", r["df_preset"])
    num("답안10", r["df_preset"].shape[1])


def split():
    from sklearn.model_selection import train_test_split
    p = ref()["df_preset"]
    return train_test_split(p.drop(columns="delayed"), p["delayed"], test_size=0.2, random_state=42, stratify=p["delayed"])


def q11():
    p = ref()["df_preset"]
    need("delayed" not in get("X").columns, "X에 정답 컬럼 delayed가 들어 있어요. (데이터 누수)")
    frame("X", p.drop(columns="delayed"))
    need(np.array_equal(np.asarray(get("y")), p["delayed"]), "`y` 가 delayed 컬럼과 달라요.")
    a, b, c, d = split()
    ua, ub, uc, ud = (get(k) for k in ["X_train", "X_valid", "y_train", "y_valid"])
    need(len(ua) == len(a) and len(ub) == len(b), "훈련/검증 크기가 달라요. 비율과 '받는 변수 순서'(X_train, X_valid, y_train, y_valid)를 확인하세요.")
    need(len(uc) == len(c) and len(ud) == len(d), "y_train / y_valid 크기가 달라요. 받는 변수 순서를 확인하세요.")
    need(np.array_equal(np.asarray(uc), c) and np.array_equal(np.asarray(ud), d), "나뉜 결과가 달라요. stratify와 random_state를 확인하세요.")
    frame("X_train", a)
    frame("X_valid", b)


def q12():
    from sklearn.preprocessing import StandardScaler
    a, b, _, _ = split()
    s = get("scaler")
    need(isinstance(s, StandardScaler), "`scaler` 는 StandardScaler 객체여야 해요.")
    ut, uv = get("X_train_scaled"), get("X_valid_scaled")
    cols = list(get("X").columns)
    a, b = a[cols], b[cols]
    t = StandardScaler().fit(a)
    need(np.shape(ut) == a.shape and np.shape(uv) == b.shape, "스케일링 결과의 크기가 달라요. X_train / X_valid를 바꿔 넣지 않았나요?")
    need(np.allclose(ut, t.transform(a)), "`X_train_scaled` 값이 달라요. 훈련 데이터로 fit_transform 하세요.")
    if np.allclose(uv, StandardScaler().fit_transform(b)):
        raise Wrong("검증 데이터에 fit_transform을 썼어요! 검증은 훈련에서 배운 기준으로 transform만 합니다. (DAY18 9번과 같은 실수)")
    need(np.allclose(uv, t.transform(b)), "`X_valid_scaled` 값이 달라요.")
    need(np.allclose(s.mean_, t.mean_), "`scaler` 가 훈련 데이터가 아닌 다른 데이터로 다시 fit됐어요.")
    num("답안12", round(float(t.transform(b).max()), 2), 1e-6, [(float(t.transform(b).max()), "소수 둘째 자리까지 반올림하세요."),
        (round(float(t.transform(a).max()), 2), "훈련 데이터의 최댓값이에요.")])


def q13():
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier
    dt, rf = get("dt"), get("rf")
    need(isinstance(dt, DecisionTreeClassifier), "`dt` 는 DecisionTreeClassifier여야 해요. (분류 문제입니다)")
    need(isinstance(rf, RandomForestClassifier), "`rf` 는 RandomForestClassifier여야 해요. (분류 문제입니다)")
    need((dt.max_depth, dt.min_samples_split, dt.random_state) == (5, 10, 42), "`dt` 의 하이퍼파라미터를 확인하세요.")
    need((rf.n_estimators, rf.max_depth, rf.random_state) == (200, 7, 42), "`rf` 의 하이퍼파라미터를 확인하세요.")
    need(hasattr(dt, "tree_") and hasattr(rf, "estimators_"), "모델을 만들기만 하고 학습(fit)하지 않았어요.")
    xt, yt = np.asarray(get("X_train_scaled")), np.asarray(get("y_train"))
    for name, m, new in [("dt", dt, DecisionTreeClassifier(**dt.get_params())), ("rf", rf, RandomForestClassifier(**rf.get_params()))]:
        need(m.n_features_in_ == xt.shape[1] and np.allclose(new.fit(xt, yt).predict_proba(xt), m.predict_proba(xt)),
             f"`{name}` 이(가) X_train_scaled, y_train으로 학습되지 않았어요.")
    need(str(get("답안13")) == get("X").columns[np.argmax(rf.feature_importances_)], "`답안13` 이 달라요. rf의 중요도와 X.columns를 짝지어 가장 큰 변수 이름을 찾으세요.")


def q14():
    from sklearn.metrics import confusion_matrix, f1_score, recall_score
    xv, yv = np.asarray(get("X_valid_scaled")), np.asarray(get("y_valid"))
    pd_, pr = get("dt").predict(xv), get("rf").predict(xv)
    need(np.array_equal(get("y_pred_dt"), pd_), "`y_pred_dt` 가 달라요. dt로 X_valid_scaled를 예측하세요.")
    need(np.array_equal(get("y_pred_rf"), pr), "`y_pred_rf` 가 달라요. rf로 X_valid_scaled를 예측하세요.")
    cm = confusion_matrix(yv, pr)

    def heat(fig):
        a = fig.axes[0]
        arr = [np.asarray(c.get_array()).ravel() for c in a.collections if c.get_array() is not None]
        texts = [t.get_text() for t in a.texts]
        staged([
            (lambda: len(arr) > 0 and arr[0].size == 4, "혼동행렬 heatmap을 찾지 못했어요."),
            (lambda: not np.allclose(arr[0], cm.T.ravel()) or np.allclose(cm, cm.T), "행과 열이 뒤집혔어요. confusion_matrix(실제값, 예측값) 순서입니다."),
            (lambda: np.allclose(arr[0], cm.ravel()), "heatmap 값이 rf의 혼동행렬과 달라요."),
            (lambda: len(texts) == 4, "칸 안에 숫자가 없어요. annot 옵션을 확인하세요."),
            (lambda: texts == [str(v) for v in cm.ravel()], "숫자가 정수로 보이지 않아요. fmt 옵션을 확인하세요."),
        ])
    recent_figure(heat)
    num("rf_recall", recall_score(yv, pr), traps=[(recall_score(pr, yv), "실제값과 예측값의 순서가 바뀌었어요. (precision이 나옵니다)")])
    fd, fr = f1_score(yv, pd_), f1_score(yv, pr)
    num("dt_f1", fd)
    num("rf_f1", fr)
    need(get("답안14") == ("rf" if fr > fd else "dt"), "`답안14` 가 달라요. F1은 높을수록 좋습니다. 문자열 'dt' 또는 'rf'로 저장하세요.")


def q15():
    yt, yv = np.asarray(get("y_train")), np.asarray(get("y_valid"))
    need(yt.ndim == 1 and yv.ndim == 1, "y_train / y_valid를 덮어썼어요. 원-핫 결과는 y_train_ohe, y_valid_ohe에 저장하세요. (11번 셀부터 다시 실행)")
    ot, ov = np.asarray(get("y_train_ohe")), np.asarray(get("y_valid_ohe"))
    need(ot.shape == (len(yt), 2) and ov.shape == (len(yv), 2), "원-핫 정답의 shape가 (행 수, 2)가 아니에요. to_categorical을 확인하세요.")
    need(np.array_equal(ot.argmax(1), yt) and np.array_equal(ov.argmax(1), yv), "원-핫 정답의 값이 y_train / y_valid와 맞지 않아요.")
    m = get("model")
    got = []
    for l in m.layers:
        k = type(l).__name__
        if k == "Dense":
            got.append((k, l.units, l.activation.__name__))
        elif k == "Dropout":
            got.append((k, round(float(l.rate), 3)))
        elif k != "InputLayer":
            got.append((k,))
    exp = [("Dense", 64, "relu"), ("BatchNormalization",), ("Dropout", .2), ("Dense", 32, "relu"), ("Dropout", .2), ("Dense", 2, "softmax")]
    need(got == exp, f"층 구성이 달라요.\n   내 모델: {got}")
    need(m.input_shape[-1] == get("X").shape[1], "입력 크기는 특성(컬럼) 수여야 해요.")
    need(type(getattr(m, "optimizer", None)).__name__ == "Adam", "optimizer는 adam이에요.")
    loss = m.loss if isinstance(m.loss, str) else getattr(m.loss, "name", "")
    need(loss == "categorical_crossentropy", f"손실함수가 달라요. (내 설정: {loss}) 정답이 원-핫이고 출력이 softmax일 때 쓰는 손실함수입니다.")
    e, c = get("estop"), get("checkpoint")
    need(type(e).__name__ == "EarlyStopping" and (e.monitor, e.patience, bool(e.restore_best_weights)) == ("val_loss", 5, True), "`estop` 의 설정을 확인하세요. (val_loss, patience 5, 최적 가중치 복원)")
    need(type(c).__name__ == "ModelCheckpoint" and c.monitor == "val_loss" and c.save_best_only and Path(str(c.filepath)).name == _MODEL_FILE, "`checkpoint` 의 설정을 확인하세요. (파일명, val_loss, 최적 모델만 저장)")
    h = get("history")
    need(hasattr(h, "history"), "`history` 에 model.fit()의 결과를 저장하세요.")
    need("val_loss" in h.history, "검증 손실이 없어요. validation_data를 지정하세요.")
    need("accuracy" in h.history, "metrics에 accuracy가 없어요.")
    need(h.params["epochs"] == 50, "epochs는 50이에요.")
    need(h.params["steps"] == int(np.ceil(len(yt) / 32)), "batch_size가 32가 아니거나, 학습에 쓴 데이터 양이 달라요.")
    need(Path(_MODEL_FILE).is_file(), "저장된 모델 파일이 없어요. fit의 callbacks에 checkpoint를 넣었나요?")
    loss_file = saved_model().evaluate(np.asarray(get("X_valid_scaled")), ov, verbose=0)[0]
    need(abs(loss_file - min(h.history["val_loss"])) < 1e-3, "저장된 모델이 이번 학습의 최적 모델이 아니에요. callbacks=[estop, checkpoint]와 validation_data를 확인하고 다시 학습하세요.")


def q16():
    from sklearn.metrics import f1_score
    b = get("best_model")
    need(b is not get("model"), "`best_model = model` 은 파일을 불러온 것이 아니에요. load_model()을 쓰세요.")
    need(hasattr(b, "evaluate"), "`best_model` 이 Keras 모델이 아니에요.")
    f = saved_model()
    xv, ov = np.asarray(get("X_valid_scaled")), np.asarray(get("y_valid_ohe"))
    pf = f.predict(xv, verbose=0)
    need(np.allclose(b.predict(xv, verbose=0), pf, atol=1e-5), f"`best_model` 이 저장된 {_MODEL_FILE}과 달라요.")
    loss, acc = f.evaluate(xv, ov, verbose=0)
    tl, ta = f.evaluate(np.asarray(get("X_train_scaled")), np.asarray(get("y_train_ohe")), verbose=0)
    num("dl_loss", loss, 1e-4, [(acc, "loss와 accuracy가 바뀌었어요. evaluate()는 [loss, metric] 순서로 돌려줍니다."), (tl, "훈련 데이터로 평가했어요. 검증 데이터를 넣으세요.")])
    num("dl_acc", acc, 1e-4, [(ta, "훈련 데이터로 평가했어요. 검증 데이터를 넣으세요.")])
    p = np.asarray(get("y_pred_dl"))
    need(p.ndim == 1, f"`y_pred_dl` 은 1차원이어야 해요. (내 shape: {p.shape}) 확률에서 argmax로 클래스를 고르세요.")
    need(len(p) == len(pf), "`y_pred_dl` 의 길이가 검증 데이터 수와 달라요. argmax의 axis를 확인하세요.")
    need(np.array_equal(p, pf.argmax(1)), "`y_pred_dl` 값이 달라요. 행마다(axis=1) 확률이 가장 큰 열 번호를 고르세요.")
    num("dl_f1", f1_score(np.asarray(get("y_valid")), pf.argmax(1)))


def q17():
    h = get("history").history

    def curve(fig):
        a = fig.axes[0]
        ls = a.get_lines()
        staged([
            (lambda: len(ls) >= 2, "한 그래프에 선이 두 개 있어야 해요."),
            (lambda: len(ls) == 2 and len(ls[0].get_ydata()) == len(h["accuracy"]) and np.allclose(ls[0].get_ydata(), h["accuracy"])
             and np.allclose(ls[1].get_ydata(), h["val_accuracy"]), "선의 값이 달라요. history.history의 accuracy, val_accuracy를 순서대로 그리세요."),
            (lambda: a.get_title() == "Model Accuracy", "제목이 달라요. (plt.show()보다 먼저 써야 합니다)"),
            (lambda: a.get_xlabel() == "Epochs", "X축 이름이 달라요."),
            (lambda: a.get_ylabel() == "Accuracy", "Y축 이름이 달라요."),
            (lambda: legend_texts(a) == ["Train", "Validation"], "범례가 달라요. label을 쓰고 plt.legend()를 호출했나요?"),
        ])
    recent_figure(curve)
    num("답안17", int(np.argmin(h["val_loss"])) + 1, traps=[
        (int(np.argmin(h["val_loss"])), "argmin은 0부터 세요. 에포크는 1부터 시작합니다."),
        (int(np.argmax(h["val_accuracy"])) + 1, "val_accuracy가 아니라 val_loss가 가장 낮은 에포크예요.")])


def q18():
    nx = get("new_X")
    s = np.asarray(get("new_scaled"))
    from sklearn.preprocessing import StandardScaler
    base = StandardScaler().fit(split()[0][list(nx.columns)])
    need(np.allclose(get("scaler").mean_, base.mean_), "새 데이터로 scaler를 다시 fit했어요! transform만 쓰세요. (12번 셀을 다시 실행해 scaler를 되돌린 뒤 푸세요)")
    exp = base.transform(nx)
    need(s.shape == exp.shape, f"`new_scaled` 의 shape가 달라요. (내 shape: {s.shape})")
    need(np.allclose(s, exp), "`new_scaled` 값이 달라요. 12번의 scaler로 transform만 하세요.")
    p = saved_model().predict(exp, verbose=0)
    u = np.asarray(get("new_proba"))
    need(u.shape == p.shape, f"`new_proba` 는 predict 결과 전체예요. shape는 {p.shape}이어야 합니다. (내 shape: {u.shape})")
    need(np.allclose(u, p, atol=1e-4), "`new_proba` 가 best_model의 예측과 달라요. new_scaled를 넣었는지 확인하세요.")
    a = np.asarray(get("답안18")).ravel().tolist()
    need(not all(isinstance(v, (int, float)) for v in a), "숫자 그대로예요. le_target.inverse_transform()으로 'N'/'Y'로 되돌리세요.")
    need([str(v) for v in a] == ["NY"[i] for i in p.argmax(1)], "`답안18` 이 달라요. 행마다 argmax → inverse_transform 순서를 확인하세요.")


_CHECKS = {i: globals()[f"q{i}"] for i in _POINTS}


def check(n):
    """n번 답안을 채점한다."""
    try:
        _CHECKS[n]()
    except Wrong as e:
        ok, msg = False, str(e)
    except Exception as e:
        ok, msg = False, f"채점 중 오류가 났어요. 변수의 형태를 확인하세요. ({type(e).__name__}: {str(e)[:150]})"
    else:
        ok, msg = True, ""
    _passed[n] = ok
    if ok:
        print(f"✅ {n}번 정답! (+{_POINTS[n]}점)   현재 {_total()}점")
        return
    print(f"❌ {n}번 다시 확인해 보세요.\n   {msg}")
    before = [i for i in range(1, n) if not _passed.get(i)]
    if before:
        print(f"   ※ 앞 문항 {before}번이 아직 정답 처리되지 않았어요. 그 영향일 수 있으니 먼저 확인하세요.")


def _total():
    return sum(_POINTS[i] for i, ok in _passed.items() if ok)


def score():
    """지금까지의 채점 결과를 모아 보여준다."""
    for title, qs in [("데이터 분석", range(1, 4)), ("데이터 전처리", range(4, 13)), ("AI 모델링", range(13, 19))]:
        got = sum(_POINTS[i] for i in qs if _passed.get(i))
        print(f"{title:<8} {got:>3} / {sum(_POINTS[i] for i in qs)}점   " + " ".join(f"{i}{'✅' if _passed.get(i) else '❌' if i in _passed else '⬜'}" for i in qs))
    t = _total()
    print(f"\n총점 {t} / 100점 → {'합격선(80점) 통과 🎉' if t >= 80 else '합격선은 80점입니다.'}")
